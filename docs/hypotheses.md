# Ipotesi del Passo 1, fissate prima dei dati

Soglie copiate da `TODO_TRACK6.md` §4. Questo file entra nel repository **prima** di E1: la data del commit lo prova. Se qualcosa cambia dopo aver visto i dati, si aggiunge in fondo, datato, senza riscrivere quanto sopra.

## Convenzioni
- VLM di Psi0: 28 layer. *Primi* = L0-L9, *medi* = L10-L17, *tardivi* = L18-L27. Si riporta sempre anche la curva completa.
- Gruppi di token: `img` (77 token immagine), `last` (ultimo token), `lang` (tutti gli altri: template della chat e istruzione).
- "Sito l" = residual stream **dopo** il layer l, comprese le feature visive che Qwen3-VL somma dopo i layer 0, 1 e 2 (deepstack).
- `D` = distanza L2 (RMS) tra chunk normalizzati, sulle sole dimensioni d'azione che nel task si muovono. `R = (D(a_B) − D(a_patch)) / D(a_B)`.
- Coppia valida: `D(a_B) ≥ 3 · D_seed`.
- IC al 95%: bootstrap sugli episodi (quello di A), con i task come strati di pari peso.

## H1 — L'informazione dell'immagine passa nei primi layer (E2)
- **Supportata se** patchando `img` in L0-L9 `R > 0,5` in media, in L18-L27 `R < 0,1`, con IC separati; vale in almeno 2 task su 3 e in nessuno il pattern si inverte.
- **Smentita se** in L18-L27 `R ≥ 0,3`, oppure in L0-L9 `R < 0,2`.
- **Inconclusa** negli altri casi (pattern diverso da task a task, `D(a_B)` troppo vicino al rumore).

## H2 — I layer tardivi non fanno il lavoro (E3, E4)
- **Supportata se** `D_skip(tardivi) < 0,1 · D_skip(iniziali)` con IC separati, norma di aggiornamento dei tardivi < metà di quella dei primi, CKA tra layer tardivi consecutivi > 0,9.
- **Smentita se** saltare layer tardivi sposta l'azione quanto o più dei layer iniziali.
- **Inconclusa se** le tre misure non concordano.
- Finestre: L0-3, L4-7, …, L24-27. Iniziali = L0-3 e L4-7; tardivi = L20-23 e L24-27. L24-27 si riporta anche da sola.

## H3 — Presente ≠ usata (E4 accanto a E2)
- **Supportata se** esistono layer con sonda alta (accuratezza sul task > 0,9, o `R²` sull'azione > 0,7) **e** `R < 0,1` nel patching, sullo stesso gruppo di token.
- **Smentita se** la sonda e `R` crescono insieme ovunque.
- **Inconclusa se** la sonda è alta ovunque ma gli IC di `R` sono troppo larghi.

## Precisazioni decise prima dei dati
1. **Sei task invece di tre.** "2 task su 3" diventa "almeno 4 su 6".
2. **Un expert per task.** Non esiste un checkpoint multi-task: i sei checkpoint SIMPLE condividono lo stesso VLM congelato (625 tensori identici) e cambiano solo l'expert. Ogni coppia usa l'expert, la normalizzazione e lo **stato del robot di A**, anche per `a_B`: così l'unica differenza tra `a_A` e `a_B` è ciò che entra nel VLM.
3. **Coppie "stesso task"**: istruzione identica, cambia solo l'immagine. Sono la prova principale di H1. **Coppie "task diverso"**: cambiano immagine e istruzione, e l'expert di A vede un'immagine per cui non è stato addestrato; si riportano a parte.
4. **Architettura (P6), che pesa su H1.** L'expert legge **tutti** i token dell'**ultimo** layer, quindi anche i token `img`. Un patch di `img` in L27 cambia direttamente ciò che l'expert legge: `R` tardivo può essere alto senza che i layer tardivi elaborino nulla. Le soglie di H1 restano quelle del piano, ma in più si scompone l'effetto del patch `img` al sito l:
   - **via testo** (`img→text`): l'expert riceve i token `img` della run B non modificata e i token di testo della run patchata. Misura quanta informazione visiva passa ai token di testo **dopo** il layer l (in L27 è 0 per costruzione);
   - **diretta** (`img→direct`): il contrario, token `img` patchati e testo di B.
5. **Deepstack.** Dopo un patch `img` in L0 o L1, le feature visive di B vengono ancora sommate ai layer seguenti. Analisi principale: si lascia così (si patcha solo il residual stream). Sensibilità: si portano con sé anche quelle di A.
6. **Il controllo "patch di `lang` con la stessa istruzione deve dare R ≈ 0"** vale in senso stretto solo sugli embedding, prima del layer 0. Nei layer dopo, i token di testo hanno già letto l'immagine di A: un `R > 0` lì è il passaggio immagine → testo, non un errore.
7. **Sonda sull'azione**: `R²` principale **dentro il task** (azione e attivazioni centrate per task con le medie del train). Senza, basta riconoscere il task per avere un `R²` alto.
8. **Controllo a etichette rimescolate**: con sei task il caso è ≈ 1/6, non 0,5. Le etichette si rimescolano per episodio.

## Scelte fissate durante E0 (dopo i controlli, prima di E1)
La prima esecuzione di E0 non passava due controlli. Cause trovate e rimedi:

9. **Più rumori per coppia.** In alcuni frame la policy ha due modi d'azione (`D_seed` alto) e un arrotondamento bf16 può far cambiare modo a un singolo rumore (distanze fino a 0,4 tra due calcoli equivalenti, contro 0,002 di norma). Perciò ogni `D` è la media su K rumori iniziali, gli stessi in tutte le condizioni: K = 8 in E1, K = 4 in E2 ed E3. Il controllo in batch guarda l'errore medio sulle coppie valide (< 2% di `D(a_B)`), non il caso peggiore su un rumore.
10. **Frame casuale C (E0.3).** Un frame qualsiasi dello stesso task a volte chiede già la stessa azione di A: allora copiarlo "recupera" senza che il controllo dica nulla. C si estrae a caso tra i frame con `D(a_C) ≥ D(a_B)`, e i controlli si valutano solo su coppie valide.

---

# Ipotesi del Passo 2 (accel), fissate prima dei rollout — 26/12/2026

Soglie copiate da `TODO_TRACK6.md` §13.

## H4 — L'accel distingue gli episodi falliti dai riusciti (E7)
Unità: episodio; punteggio = picco del CUSUM; `Test_Fail` contro `Holdout_OK`, un task alla volta.
- **Supportata se** AUROC ≥ 0,85, detection ≥ 80% e falsi allarmi ≤ 10% in almeno 2 task su 3, battendo le baseline (durata, norma del chunk, dispersione).
- **Smentita se** AUROC < 0,75, oppure non batte la baseline di durata/fase.
- **Inconclusa** negli altri casi o con IC troppo larghi.

## H5 — L'allarme scatta poco dopo l'onset (E7)
- **Supportata se** sugli episodi con onset annotato la mediana del ritardo è ≤ 4 chiamate, con detection ≥ 80% e FPR ≤ 10%.
- **Smentita se** la mediana è > 10 chiamate o la detection < 50%.
- **Inconclusa se** IQR > 8 chiamate senza causa identificata.

## Scelte fissate
1. **Configurazione unica** per calibrazione e test: MuJoCo, RTC di training, `action_exec_horizon` 20 (chunk di 30, 10 righe congelate), 10 passi di denoising, checkpoint 40000, 3 campioni per chiamata (solo per la baseline dispersione: le azioni eseguite non cambiano). Senza RTC nei rollout esplorativi di VLA-harness non c'era nessun successo, quindi nessuna calibrazione possibile.
2. **accel** sui primi 9 passi di denoising, sulle righe eseguite **e generate** (10-19; 0-19 alla prima chiamata), tutte le 36 dimensioni.
3. **CUSUM** c = 0,25; soglia conformal α = 0,1; una calibrazione per task.
4. **Divisione** (per task, seme 0): successi mescolati, `max(9, metà)` in `Cal_OK`, il resto in `Holdout_OK`; tutti i fallimenti in `Test_Fail`. Task con meno di 9 successi in calibrazione o senza successi tenuti fuori: esclusi da H4/H5.
5. **Ritardo** = chiamata dell'allarme − chiamata dell'onset. `timely` 0-4, `late` > 4, `early` < 0 (non conta come ritardo, si riporta a parte).
6. **Baseline `disagreement` non usata:** con l'RTC di training le righe in comune tra due chunk consecutivi sono quelle congelate, quindi coincidono per costruzione.
7. **Onset** annotato sui video prima di calcolare qualsiasi accel sugli episodi (`docs/annotation_guide.md`).

## Modifica del 26/12/2026 — H4 a parità di lunghezza
Decisa dopo aver visto esiti e durate della pilota (i successi finiscono quasi tutti in 200-220 step, i fallimenti arrivano quasi tutti a 800) e **prima** di calcolare accel su qualsiasi rollout. Sostituisce il punteggio di H4.

- **Perché.** Il CUSUM accumula nel tempo: un episodio lungo può superare la soglia solo perché è lungo, e la durata da sola separa quasi perfettamente le due classi.
- **Orizzonte D** (per task): quantile conforme (α = 0,1) delle durate, in chiamate, dei successi in `Cal_OK`. Dopo D basta un orologio per dire che qualcosa non va.
- **Verdetto principale di H4:** calibrazione e test sulle sole prime D chiamate di ogni episodio. Soglie di H4 invariate. La condizione "batte la durata" diventa: accel segnala **prima** di D, cioè quando l'orologio non ha ancora detto nulla.
- **Secondari:** episodi interi; numero di fallimenti con onset dopo D (nel verdetto principale restano come fallimenti, ma l'onset non è osservabile).
- **H5** resta sugli episodi interi (il ritardo si misura dall'onset).
- **Scartato:** ricampionare ogni episodio allo stesso numero di istanti sul tempo normalizzato. Richiede di conoscere la durata finale, quindi non è calcolabile in tempo reale, e confronta fasi diverse del task. Resta solo come grafico descrittivo (E8-B).

## Dimensione del campione (stessa data)
10 + 10 + 15 è il minimo, non l'obiettivo. Per task: almeno 30 successi in `Cal_OK` + `Holdout_OK` (meglio 50) e almeno 20 fallimenti, da una griglia di livelli, condizioni e semi fissata prima e usata per intero. I rollout della pilota fanno parte del campione (stessa configurazione).

## Seconda modifica del 26/12/2026 — ammissione dei task, divisione e lunghezza comune
Fatta **prima** di annotare e di calcolare accel su qualsiasi rollout.

- **Ammissione a H4/H5** (per task): almeno 9 successi in `Cal_OK` **e** 9 in `Holdout_OK`, cioè almeno 18 successi. Sostituisce la scelta 4 sopra.
- **Divisione:** successi mescolati (seme 0), metà in `Cal_OK` e metà in `Holdout_OK` (se dispari, quello in più va in `Holdout_OK`). Si applica una volta sola, a campagna finita, su tutti gli episodi, pilota compresa.
- **Una sola lunghezza comune:** D, il quantile conforme delle durate dei successi di `Cal_OK`. Vale per H4 (E7), per la sensibilità (E6) e per il confronto con e senza CUSUM (E8-C). Il taglio alla durata mediana che era in E8-B è tolto.
- **E8-B** resta descrittivo (correlazione durata/picco, accel su tempo normalizzato): nessun verdetto.

## Griglia della campagna, fissata il 26/12/2026 dopo la pilota (esiti visti, accel mai calcolato)
- **BendPick e OpenTrashCan:** livello 0, condizioni 0-9, semi 0-9 (100 rollout per task), usati tutti. I 5 rollout della pilota ne fanno parte.
- **XMovePick:** SIMPLE manda "bend to pick up the cracker box", il checkpoint è addestrato su "move forward to pick up the cracker box". Si usa il testo di addestramento; i 5 rollout fatti con quello di SIMPLE sono scartati. Se la prova (condizioni 0-4, seme 0) dà almeno 2 successi, stessa griglia degli altri.
- **BendHandover, HugContainer, Locomotion:** 0 successi su 5 nella pilota, fuori da H4/H5. La scelta dei task dipende dall'esito: va dichiarato.
- Se a griglia finita mancano successi o fallimenti, si aggiungono semi (10 in su) a tutte le condizioni del task, e si dichiara.

## Terza modifica del 26/12/2026 — solo OpenTrashCan, errori recuperati a parte
Fatta **dopo** aver visto esiti e annotazioni, **prima** di calcolare accel su qualsiasi rollout.

- **Un solo task, OpenTrashCan.** BendPick è tolto da H4/H5: 92 successi su 100 e tutti gli 8 fallimenti nella stessa condizione iniziale (la 1), quindi accel potrebbe riconoscere la scena invece del fallimento. La griglia con i semi 10-24 è stata interrotta e i suoi 46 rollout scartati. Il criterio "almeno 2 task su 3" diventa "OpenTrashCan supera le soglie": il risultato non dice nulla sugli altri task.
- **Annotazione:** 64 fallimenti, 28 successi al primo tentativo, 8 successi dopo un tentativo a vuoto (`data/step2/events.csv`).
- **Divisione:** solo i 28 successi puliti vanno in `Cal_OK` (14) e `Holdout_OK` (14), seme 0; gli 8 con errore recuperato in `Test_Recovered`; i 64 fallimenti in `Test_Fail`. Sono 28 successi puliti, meno dei 30 previsti. D è calcolato sui successi puliti.
- **Secondario:** la divisione precedente (36 successi mescolati), `make_splits(clean=False)`.
- **Errori recuperati** (descrittivo, 8 episodi, episodi interi): quota con allarme; ritardo `allarme − inizio dell'errore` in chiamate; "sull'errore" se è fra 0 e 4; confronto con la quota di `Holdout_OK` che ha un allarme.
- **Limite:** calibrare solo sui successi puliti richiede che qualcuno li abbia guardati; in uso reale non è gratis.

## Quarta modifica del 27/12/2026 — due task, due livelli, divisione a metà per livello
Fatta **dopo** aver visto esiti e annotazioni, **prima** di calcolare accel su qualsiasi rollout.

- **Task:** OpenTrashCan e PushOfficeChair (aggiunta), livelli 0 e 2, 100 rollout per livello con le stesse condizioni e gli stessi semi. Il livello 1 è saltato: in MuJoCo cambia solo gli oggetti di contorno sul tavolo.
- **Ogni task per conto suo:** soglia, D e verdetto. Nessun risultato unisce i due task.
- **Divisione:** per ogni task **e livello**, successi puliti mescolati (seme 0), metà in `Cal_OK` e metà in `Holdout_OK` (se dispari, quello in più va in `Holdout_OK`). Così calibrazione e test hanno la stessa miscela di livelli, condizione richiesta dalla soglia conformal. Errori recuperati e fallimenti come nella terza modifica.
- **Secondario:** soglia calibrata sui soli successi di `Cal_OK` del livello 0, provata sul livello 2.
- **PushOfficeChair:** verdetto riportato anche senza i fallimenti `stuck_after_grasp`, il cui istante è stimato con confidenza bassa.

## Quinta modifica del 27/12/2026 — finestra D + 4 e controllo a pari durata
Fatta **prima** di calcolare accel su qualsiasi rollout. D resta il quantile conforme delle durate dei successi di `Cal_OK`.

- **Finestra del verdetto principale di H4:** calibrazione e test sulle prime **D + 4** chiamate (4 è il ritardo massimo di un allarme `timely`). Vale anche per E6 ed E8-C. Con D chiamate, 16 fallimenti su 136 di OpenTrashCan avevano l'onset fuori dalla finestra; con D + 4 sono 3.
- **Controllo a pari durata:** i fallimenti hanno più chiamate dei successi, quindi più occasioni di superare la soglia. Ogni coppia (fallimento di `Test_Fail`, successo di `Holdout_OK`) si confronta sul picco del CUSUM nelle sole chiamate che **entrambi** hanno, dentro la finestra. Se l'IC al 95% di questa AUROC non sta sopra 0,5, la separazione si attribuisce alla durata e H4 non è supportata.
- **Si riporta anche** la quota di fallimenti con allarme prima di D, cioè quando contare le chiamate non dice ancora nulla.

## Sesta modifica del 28/12/2026 — le righe congelate sono 7, non 10
Trovata da E5, che non confronta successi e fallimenti. **Corregge un errore di fatto** nella scelta 2: l'RTC di training congela `d = min(Ta//2, Tp − Ta, max_delay − 1) = 7` righe, non `Tp − Ta = 10` (sui rollout registrati le righe 0-6 ripetono il chunk precedente, la 7 no).

- Il criterio resta quello fissato, "righe eseguite e generate": sono le **righe 7-19** (0-19 alla prima chiamata).
- Soglie, p, c, α, divisioni e finestre invariati.
- Qualsiasi numero calcolato con le righe 10-19 va ricalcolato.

## Settima modifica del 29/12/2026 — un solo monitor per tutti i task
Decisa per lo scopo del lavoro: un allarme **generalista**. Fatta dopo aver visto accel sui soli `Cal_OK`, task per task (E5 ed E6), e **prima** di confrontare successi e fallimenti (E5 aveva contato gli episodi con allarme sull'insieme dei rollout, senza guardare l'esito). Sostituisce "ogni task per conto suo" della quarta modifica.

- **Un task solo:** OpenTrashCan e PushOfficeChair insieme. Un solo μ₀, σ, η (da tutto `Cal_OK`), un solo D (quantile conforme delle durate di tutti i successi di `Cal_OK`), una sola finestra D + 4, un solo verdetto per H4 e H5.
- **H4 e H5:** soglie invariate, valutate sull'insieme. Cade il criterio "almeno 2 task su 3".
- **Divisioni invariate** (per task e livello, seme 0): l'insieme ha in calibrazione e test gli stessi task, ma non nelle stesse proporzioni tra successi e fallimenti.
- **Descrittivo, senza verdetto:** falsi allarmi, detection, ritardo e AUROC per singolo task, sempre con la soglia comune. Serve perché la miscela dei task può da sola spostare l'AUROC dell'insieme.
- **Ammissione** (9 successi in `Cal_OK` e 9 in `Holdout_OK`): sull'insieme.
- **Secondari** (soglia dal solo livello 0 provata sul livello 2; PushOfficeChair senza `stuck_after_grasp`): stessa soglia comune.

## Ottava modifica del 29/12/2026 — i task pesano uguale nella calibrazione
Fatta dopo la settima, visti i soli `Cal_OK` (23 OpenTrashCan, 50 PushOfficeChair) e **prima** di confrontare successi e fallimenti.

- Ogni episodio di `Cal_OK` pesa 1 / (numero di task × episodi del suo task): ciascun task vale metà.
- **μ₀, σ:** media e deviazione standard della miscela alla pari (media delle varianze più dispersione delle medie).
- **η e D:** quantile conforme pesato, il più piccolo valore con peso cumulato ≥ (1 − α)(M + 1) / M. Con pesi uguali coincide con la formula di prima.
- La garanzia α vale (approssimativamente) per un episodio preso da un task scelto a caso, non per ogni task.
- La versione non pesata si riporta accanto in E6.

## Nona modifica del 29/12/2026 — precisazioni di E7
Scritta e committata **prima** di confrontare successi e fallimenti (visti finora: esiti, durate, annotazioni e accel sui soli `Cal_OK`). Soglie di H4 e H5 invariate.

- **Una sola soglia.** μ₀, σ, η sono quelli di E6 (tutto `Cal_OK`, pesato per task, tagliato a D + 4) e valgono anche per H5 e per le analisi sugli episodi interi: un monitor in tempo reale ne ha una sola. Il secondario "soglia dal solo livello 0" ricalcola μ₀, σ, η sul `Cal_OK` del livello 0, con la stessa finestra D + 4.
- **Controllo "errore + 4" (aggiunta, senza verdetto).** Per ogni coppia (fallimento di `Test_Fail` con onset annotato, successo di `Holdout_OK`) si confronta il picco del CUSUM fino alla chiamata onset + 4, dentro la finestra D + 4; se il successo è già finito vale il suo picco finale. Il verdetto resta al controllo a pari durata della quinta modifica.
- **"Battere le baseline".** Norma del chunk e dispersione passano per la stessa procedura di accel (calibrazione su `Cal_OK`, CUSUM, finestra D + 4). accel le batte se ha AUROC più alta di ciascuna; si riporta l'IC al 95% della differenza (stessi episodi ricampionati) e, se contiene 0, il vantaggio si dichiara non dimostrato. La durata resta valutata dal controllo a pari durata e dalla quota di allarmi prima di D. Se accel non batte norma o dispersione, H4 non è supportata.
- **Allarmi in anticipo.** La detection del verdetto resta "un allarme in qualunque chiamata"; accanto si riporta la detection **senza** gli `early`.
- **Intervalli.** Il verdetto usa i valori puntuali. Accanto al bootstrap sugli episodi si riporta un bootstrap sulle **scene** (task, livello, condizione iniziale; ricampionate dentro task e livello), perché i 10 tentativi di una scena si somigliano.

## Decima modifica del 30/12/2026 — E8: si fa solo C
Scritta **dopo** aver visto i risultati di E7 (H4 e H5 smentite) e **prima** di calcolare accel senza CUSUM sui test. Si eseguono solo E8-C; E8-A, E8-B ed E9-Isaac **non si fanno**: con i risultati attuali non servono a questa analisi. E8-C è descrittivo, senza verdetto: i verdetti di H4 e H5 restano quelli di E7.

- **accel grezzo:** allarme alla prima chiamata con `accel > η_grezzo`. η_grezzo è il quantile conforme pesato per task del massimo di accel di ogni episodio di `Cal_OK`, sulle prime D + 4 chiamate, con lo stesso α = 0,1 (cambia solo il CUSUM).
- **accel + CUSUM:** quello di E7, invariato.
- **Stessi episodi** (`Test_Fail`, `Holdout_OK`), finestra D + 4 ed episodi interi, con le categorie di E7 (`timely`, `late`, `early`, `missed`, `detected`).
- **Fuoco:** i fallimenti che il CUSUM non becca o becca in ritardo (che cosa ne fa il grezzo) e i reset a 0 del CUSUM (in questi episodi fino all'allarme, o fino alla fine se non c'è allarme).
