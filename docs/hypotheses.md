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
