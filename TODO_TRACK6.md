# Track 6 su Psi0 — Passo 1: dove sta l'informazione? · Passo 2: accel in tempo reale · Passo 3: Csteer (COAST)

Ultimo aggiornamento: 2026-12-15. Codice di partenza: `~/Desktop/VLA-harness` (`lib/psi0`, `scripts/psi0`).
Modello: **Psi0** (umanoide Unitree G1; VLM Qwen3-VL-2B con 28 layer + action expert a flow-matching con 6 blocchi). Reference paper: Grant et al., *Not All Features Are Created Equal* (`REFERENCE_PAPER.md`).

**Questo file contiene i Passi 1, 2 e 3** (Passo 2 dal §11, Passo 3 dal §18).

> Scadenza dell'esame: non nota. Le settimane sotto sono contate da lunedì 14 dic 2026 e sono una stima, non un vincolo.

---

## 1. Cosa vogliamo dimostrare (in una frase)

> **In Psi0 l'informazione da cui dipende l'azione viene raccolta e scritta nei primi layer del VLM. I layer tardivi la portano avanti ma, quasi, non la rielaborano.**

È la tua intuizione "il modello ragiona solo nella prima parte". Per il README (Track 6) deve diventare una **ipotesi falsificabile**, con un fenomeno misurabile, un intervento causale e dei controlli. Il resto del documento serve a questo.

### Il fenomeno misurabile
Non si misura "se il modello ragiona", ma una cosa precisa e numerica:
**quanto cambia l'azione che Psi0 predice (il chunk di 30 azioni) se modifico le attivazioni di un certo layer e di certi token.**
Se cambiarle in un layer sposta molto l'azione, quel layer *serve*. Se non la sposta, non serve (o fa solo da "corriere").

### Cosa prendiamo dal paper come premessa (già verificato dagli autori, su altri modelli)
Le usiamo come punto di partenza, senza ridimostrarle. **Vanno però citate come "dimostrate su π0.5/SmolVLA/ecc., non su Psi0"**, e tre di queste sono ciò che noi controlliamo su Psi0.

| Premessa del paper | Cosa ci dà |
|---|---|
| La visione domina la generazione dell'azione; il linguaggio conta solo se la scena è ambigua (§4.2, §4.4). | Giustifica di guardare **prima i token immagine**; il linguaggio è un gruppo da misurare ma non il protagonista. |
| Il VLM decide *quale* obiettivo, l'expert *dove/come* muoversi (§4.5). | Giustifica di studiare **il VLM da solo** nel Passo 1 e tenere l'expert come scatola chiusa. |
| In π0.5 e SmolVLA i layer tardivi tollerano di essere azzerati (§4.2). | È l'**indizio** che anche in Psi0 i layer tardivi servano poco. Su Psi0 non è verificato: è la nostra H2. |
| Un'informazione può essere decodificabile con una sonda (>99% sul prompt) ma non usata dal comportamento (§4.4). | Il **metodo** per distinguere presente/usata: lo applichiamo su Psi0 e a ogni layer (H3). |
| Il controllo giusto per un'iniezione è una direzione **casuale di pari norma** (App. C.3). | Lo riusiamo come controllo base. |

Il paper **non** dice che l'informazione stia nei primi layer: dice che un singolo punto (L16/17 dell'expert di π0.5) contiene il programma motorio. Il "primi layer del VLM di Psi0" è quindi **nostro**.

---

## 2. Glossario (solo i termini usati qui)

Il modello è una **catena di montaggio**: immagine + testo + posizione del robot entrano, passano per tante stazioni in fila (i **layer**) e all'uscita c'è l'azione.

| Parola | Significato |
|---|---|
| **Layer** | Una stazione. VLM di Psi0: 28 layer (0 = primo, 27 = ultimo). Expert: 6 blocchi. |
| **Token** | Un pezzetto di input: un'immagine è tagliata in centinaia di token, il testo in token di parole. Il **token ultimo** è l'ultimo del testo: è l'unico che "vede tutto" nel VLM. |
| **Attivazione** | I numeri che un token ha dentro il modello a un certo layer. |
| **Residual stream** | Ogni layer **somma** una correzione alle attivazioni, non le sostituisce. Quindi un'informazione scritta presto resta lì anche se nessuno la usa più. |
| **Gruppo di token** | `img` (immagine), `lang` (istruzione), `last` (ultimo token). Si interviene su un gruppo alla volta. |
| **Patching** | Faccio girare il modello su due input diversi, **A** (di riferimento) e **B** (diverso). Poi, nella run su B, **copio** le attivazioni di A in un punto preciso (un layer, un gruppo di token) e guardo se l'azione si avvicina a quella di A. Se sì, quel punto trasporta l'informazione che distingue A da B: è una prova **causale**. |
| **Layer skip** | Salto una finestra di layer (l'output = l'input) e vedo se l'azione cambia. Se non cambia, quei layer non facevano lavoro utile. |
| **Sonda lineare** | Un classificatore minuscolo che prova a indovinare una cosa (es. "che task è?") guardando solo le attivazioni di un layer. Se ci riesce, l'informazione è **presente**. **Non** prova che il modello la usi: è come trovare un libro in una stanza senza sapere se qualcuno lo legge. |
| **Norma dell'aggiornamento** | `‖h(l+1) − h(l)‖ / ‖h(l)‖`: quanto un layer cambia le attivazioni. Se è piccola, il layer "passa e basta". |
| **CKA** | Quanto due layer rappresentano i dati in modo simile (0 = diversi, 1 = identici). |
| **Rumore fisso** | L'expert parte da rumore casuale. Per confrontare due run devo dargli **lo stesso rumore**, altrimenti non so se la differenza viene dall'intervento o dal caso. |
| **Baseline / controllo** | Esperimento "sbagliato apposta": se ottengo lo stesso effetto anche lì, la mia idea non vale niente. |
| **IC (intervallo di confidenza)** | "50% ± 10%". Con pochi episodi un numero è molto incerto; l'IC lo dice. Si calcola ricampionando gli **episodi**, non i singoli frame (frame dello stesso episodio sono quasi uguali). |

---

## 3. Dati: cosa usiamo e a cosa serve (Isaac vs MuJoCo)

| Fonte | Cosa contiene | Uso nel **Passo 1** | Uso dopo |
|---|---|---|---|
| **Isaac, episodi di successo** (già registrati) | Frame della camera head, stato del robot, istruzione, per ogni chiamata al modello | **Tutto il Passo 1.** Si rigiocano i frame e si calcola **cosa avrebbe predetto Psi0** (come `replay_demonstrations.py`). Nessun simulatore in esecuzione. | Riferimento "normale" per accel e steering |
| **MuJoCo, rollout completi** | Episodi chiusi (il modello agisce) | **Non nel nucleo.** Solo un controllo finale opzionale (§8, E5) per dire se il risultato regge su immagini diverse. | **Steering** (Passo 3): serve il ciclo chiuso |

**Cosa significa "offline" (e il suo limite).** Il modello vede frame già registrati; l'azione che predice **non cambia il mondo**. Va bene per chiedersi "dove sta l'informazione nel modello", perché misuriamo la *predizione*, non il successo. Non permette di dire "il robot ce la fa / non ce la fa". **Va dichiarato nel paper come limite.**

**Cosa serve verificare subito (W1):** che per ogni chiamata esistano salvati immagine head, stato e istruzione (P5). Se mancano, il piano si ferma lì.

**Quanti dati.** Da fissare in W1 guardando cosa c'è: obiettivo **≥ 3 task diversi** (il README vieta un solo template), con **≥ 10 episodi per task**, e per ogni episodio frame campionati a distanza regolare (es. una chiamata ogni chunk). Gli IC si calcolano sugli episodi.

---

## 4. Le tre ipotesi (scritte prima di vedere i dati)

Le soglie sotto vanno copiate in `docs/hypotheses.md` **prima** di qualsiasi esperimento e non cambiate dopo. Se dopo averle viste le cambi, nel paper lo devi dire.

Convenzioni fissate **ora**: *primi layer* = **L0-L9** (le prime ~⅓ delle 28), *layer medi* = L10-L17, *layer tardivi* = **L18-L27**. Si riporta anche l'analisi senza soglie (curva completa), per mostrare che il risultato non dipende dal taglio scelto.

### H1 — Uso causale: l'informazione dell'immagine passa nei primi layer
*Patching dei token immagine, layer per layer, tra due input diversi (E2).*

| | |
|---|---|
| **Supportata se** | Patchando `img` nei layer **L0-L9** si recupera in media `R > 0,5`; patchando `img` nei layer **L18-L27** `R < 0,1`; gli IC dei due blocchi sono separati. Vale in **almeno 2 task su 3**, e in nessuno il pattern si inverte. |
| **Smentita se** | Patchando `img` nei layer tardivi `R ≥ 0,3` (il modello usa ancora l'immagine fino alla fine), **oppure** il patching nei primi layer recupera `R < 0,2` (l'info non sta lì). |
| **Inconclusa se** | Il pattern cambia da task a task, oppure `D_corrotto` è troppo vicino al rumore di fondo (vedi §5) per distinguere recupero e caso. |

### H2 — I layer tardivi non fanno il lavoro
*Layer skip a finestre (E3), più norma di aggiornamento e CKA (E4).*

| | |
|---|---|
| **Supportata se** | Saltando una finestra di 4 layer tardivi l'azione si sposta **meno** che saltando 4 layer iniziali, con `D_skip(tardivi) < 0,1 · D_skip(iniziali)` e IC separati. In parallelo la norma di aggiornamento dei layer tardivi è **< metà** di quella dei primi e il CKA tra layer tardivi consecutivi è alto (> 0,9). |
| **Smentita se** | Saltare layer tardivi sposta l'azione quanto o più dei layer iniziali. |
| **Inconclusa se** | Le tre misure (skip, norma, CKA) non concordano: allora scrivere che non c'è un pattern netto. |

> Attenzione a saltare **anche** gli ultimi layer: in molti modelli l'ultimo è speciale (prepara l'uscita). Si riportano separatamente L24-27 e L18-21.

### H3 — Presente ≠ usata: nei layer tardivi l'info c'è ma non serve
*Sonde lineari per layer (E4) **accanto** a `R` del patching (E2).*

| | |
|---|---|
| **Supportata se** | Esistono layer (attesi tardivi) con sonda **alta** (accuratezza sul task > 0,9, o `R²` sull'azione > 0,7) **e** `R < 0,1` nel patching: informazione leggibile ma non usata. |
| **Smentita se** | La sonda e `R` crescono insieme ovunque (se si legge, si usa). |
| **Inconclusa se** | La sonda è alta ovunque ma `R` è troppo rumoroso per decidere (IC larghi). |

> **Onestà verso il paper:** Grant et al. mostrano già "decodificabile ma non usato" per il *linguaggio* (§4.4). H3 non lo scopre: lo **verifica su Psi0, sull'immagine e layer per layer**. Va scritto così.

**Come si collegano:** H1 dice *dove* l'informazione viene usata; H2 dice che *dopo* non si lavora più; H3 dice che *dopo* l'informazione c'è lo stesso (si porta dietro).

---

## 5. Misura principale (`R`) e il rumore di fondo

Non esiste un "logit" nel robot: l'output è un chunk di azioni. Quindi misuriamo **distanze tra azioni**.

Per ogni coppia (A di riferimento, B diverso), con **lo stesso rumore** in tutte le chiamate:
- `a_A` = azione del modello su A (è il riferimento);
- `a_B` = azione su B, senza intervento;
- `a_patch` = azione su B dopo aver copiato in un punto le attivazioni di A.

`D(x) = ‖x − a_A‖₂` (norma L2 sul chunk, normalizzata per il numero di azioni).
**`R = (D(a_B) − D(a_patch)) / D(a_B)`**: `1` = l'intervento riporta l'azione esattamente a quella di A, `0` = non cambia nulla, `<0` = peggiora.

**Si riporta `R` anche sulle sole dimensioni importanti** (braccia/mani, locomozione) e con una seconda distanza (coseno, come nel paper), per mostrare che la conclusione non dipende da una scelta della metrica.

**Rumore di fondo (indispensabile).** Lo stesso input con **semi diversi** dà azioni leggermente diverse: `D_seed`. Un `R` ha senso solo se `D(a_B) ≫ D_seed`. Si scartano le coppie con `D(a_B) < 3 · D_seed`.

**Come si scelgono le coppie (A, B).** Controfattuali **dentro la distribuzione** (frame veri di Isaac, non rumore o zeri): lo raccomandano Zhang & Nanda (ICLR 2024) perché rumore/zeri portano il modello fuori da ciò che ha visto e i risultati diventano incoerenti.
- **Coppie "stesso task"**: A e B dallo stesso task, tempi/episodi diversi (differenza piccola).
- **Coppie "task diverso"**: A e B da task diversi (differenza grande, con istruzione diversa).
Si riportano separatamente: la differenza di istruzione mescolerebbe segnale da `lang` e da `img`.

**La trappola da evitare.** Copiare **tutto** lo stream di un layer da A dentro B ripristina l'azione a *qualsiasi* layer, perché dopo quel punto il modello vede solo roba di A: non dice nulla. Quindi si fa sempre:
- patching **per gruppo di token** (`img`, `lang`, `last`), un gruppo alla volta;
- e si guarda **se l'effetto dipende dal layer**, non il suo valore assoluto.

---

## 6. Esperimenti (E1-E5)

| # | Cosa | Output | Risponde a |
|---|---|---|---|
| **E0** | **Controlli di correttezza** (prima di tutto) | Test passati/falliti | Tutti |
| **E1** | **Rumore di fondo** e coppie valide (task diversi diff tra azioni predette)| `D_seed` (stessa task semi diversi media), elenco coppie con `D(a_B) ≥ 3·D_seed` | Base di E2 |
| **E2** | **Patching `img`/`lang`/`last` × 28 layer × coppie** (due famiglie di coppie, per ogni layer sostituisco il residual con quello di un task diverso e calcolo la distanza con task A e B e capisco se quel layer ha influenzato o menp la traiettoria(su vis, lang e last)) | Curva `R(layer)` per gruppo, IC | **H1**, H3 |
| **E3** | **Layer skip (4 layer alla volta)** (L0-3 … L24-27) | Curva `D_skip(finestra)` + azione tenuta come riferimento | **H2** |
| **E4** | **Sonde lineari per layer** su `last` e media di `img`; norma dell'aggiornamento; CKA | Curva accuratezza/`R²` per layer; norma; CKA | **H2**, **H3** |
### E0 — controlli, da passare prima di fidarsi dei numeri
1. **Test di identità:** un hook che "sostituisce l'attivazione con se stessa" deve dare azioni **identiche bit a bit**.
2. **Determinismo:** stessa osservazione + stesso rumore → stessa azione.
3. **Patch "sbagliato apposta":** sostituire con un'attivazione presa da un **frame casuale** (non di A) dello stesso gruppo e layer, a pari norma. Deve dare `R ≈ 0` o negativa.
4. **Sonda con etichette rimescolate:** deve dare **0,5** (o il caso). Se dà di più, la sonda sta imparando altro (es. il numero dell'episodio): bug.
5. **Divisione dei dati per episodio** (non per frame): nessun frame dello stesso episodio sia in train e test della sonda.

### E2 — patching (il cuore)
Per ogni coppia `(A, B)` valida e per ogni `(gruppo, layer)`: due run (`a_B` e `a_patch`, stesso rumore), calcolo `R`.
- **Direzione principale:** si copia **da A dentro B** (A = pulita, B = diversa) e si misura quanto si **recupera**.
- **Direzione di controprova (campione ridotto):** si copia **da B dentro A** e si misura quanto **si perde**. Zhang & Nanda mostrano che le due direzioni possono dare risposte diverse: se concordano, la conclusione è più solida.
- **Controlli:** (a) patch da frame casuale (E0.3); (b) patch dello stesso gruppo da A ma **su layer sbagliato** come confronto della curva; (c) patch di `lang` quando A e B hanno la **stessa istruzione**: deve dare `R ≈ 0`.
- **Dato in più:** patch di `last` a ogni layer. Se l'info "sale" nell'ultimo token man mano che i layer avanzano, `R(last)` deve **crescere** mentre `R(img)` cala: sarebbe l'immagine nitida del passaggio "scritta presto, portata dopo".

### E3 — layer skip
Per ogni frame: azione con layer saltati (4 layer per volta), per le 7 finestre. Metrica `D(a_skip, a_normale)`. Controllo: confronto con finestre **della stessa lunghezza** in zone diverse; si riporta separatamente L24-27.

### E4 — presenza (sonde) e descrizione
- **Sonde lineari** (regressione logistica o ridge) per ogni layer su `last` e su `img` (media dei token), con due bersagli: **(i)** il task (classificazione) e **(ii)** l'azione media del chunk (ridge, `R²`). Test **per episodio**.
- **Norma dell'aggiornamento** e **CKA tra layer consecutivi**: grafici statici (esiste già in `lib/common/analysis.py`).
- Le curve della sonda si disegnano **sullo stesso asse dei layer** di `R(layer)`: la figura che mostra H3.

---

## 7. Cosa riusare e cosa scrivere

### Già pronto in VLA-harness
| Componente | Dove | Uso |
|---|---|---|
| Server Psi0 con seed e registrazione | `lib/psi0/policy_server.py`, `scripts/psi0/serve_policy.py` | Chiamate al modello, rumore con seed. |
| Recorder delle attivazioni (stesso formato `.npz`) | `lib/psi0/activations.py` | Sonde, norma, CKA. **Solo lettura:** non può fare patch. |
| Replay delle demo senza simulatore | `scripts/psi0/replay_demonstrations.py`, `lib/psi0/demonstrations.py` | **È il banco di prova di tutto il Passo 1.** |
| Analisi (distanza, AUROC, CKA, dim. effettiva) | `lib/common/analysis.py` | Norma, CKA, figure. |
| Sonde | `lib/psi0/probe.py`, `scripts/psi0/train_probe.py` (verificare che esistano e funzionino sul branch usato; altrimenti commit `e87edf9`) | E4. Preferire **sonde lineari**. |
| Struttura `lib/` + `scripts/` | tutto | Coincide con la richiesta del corso (moduli, niente notebook monolitico). |

### Da scrivere
| # | Cosa | Dettagli |
|---|---|---|
| **P1** | **Verifica del formato dati** | Per ogni chiamata: immagine head, stato, istruzione, rumore usato. Elenco task/episodi disponibili. |
| **P2** | **Hook di scrittura** | Patch di un gruppo di token a un layer, e layer skip. Sui layer Qwen3-VL (`forward_hook` o sostituzione del modulo: da verificare). **Test di identità obbligatorio (E0.1).** |
| **P3** | **Rumore fisso e iniettabile** | Un rumore iniziale scelto da noi, passato a tutte le chiamate di un confronto. |
| **P4** | **Selezione delle coppie** | Genera le coppie (A,B), calcola `D_seed`, scarta quelle sotto soglia. |
| **P5** | **Calcolo di `R`, IC per episodio, tabelle e figure** | Bootstrap sugli episodi. |
| **P6** | **Verifica dell'architettura** *(importante)* | Capire **come l'expert legge il VLM**: solo l'ultimo layer, o ogni layer del VLM (come in π0)? Se l'expert legge il VLM a ogni layer, patchare un layer iniziale altera ciò che l'expert legge anche in modo diretto, e **l'interpretazione di H1 cambia**. Si controlla leggendo il codice di Psi0 *prima* di E2. |

---

## 8. Rischi e limiti da dichiarare

- **Offline = nessuna conseguenza sul mondo.** I risultati riguardano la *predizione*, non il successo. Da scrivere in "limiti".
- **Una sola camera, un solo modello, pochi task.** Non si può dire "tutti i VLA": solo Psi0, sui task usati.
- **Frame di successo = distribuzione "facile".** I layer tardivi potrebbero servire di più su input difficili. È la ragione per cui E5 (MuJoCo) vale la pena, e per cui il Passo 3 userà ciclo chiuso.
- **Patching e interazioni tra layer:** patchare un layer non isola il suo effetto (i layer successivi reagiscono). Si dice nei limiti; Zhang & Nanda lo discutono.
- **Soglie arbitrarie** (L0-9, `R > 0,5`…): scelte prima, sensibilità riportata con la curva completa.
- **Non una spiegazione completa:** E2-E4 dicono *dove* (layer e gruppo di token), non *quali componenti* (teste, MLP) né *quali feature*. Il README accetta una spiegazione parziale e onesta.

---

## 9. Calendario (stima: 3 settimane per il Passo 1)

### W1 · 14-20 dic — Setup e verifica
- [x] Reference paper scelto: Grant et al. (`REFERENCE_PAPER.md`). **Da fare:** verificare la sede su OpenReview.
- [ ] **P1** Formato dati, lista task/episodi, numero di frame.
- [ ] **P6** Leggere il codice di Psi0: come l'expert legge il VLM, nome dei layer.
- [ ] Scrivere `docs/hypotheses.md` con H1-H3, soglie, convenzioni (L0-9/L18-27), controlli — **prima di E1**.
- [ ] Nuovo branch da `develop` (es. `feature/track6-step1`).
- **Uscita:** ipotesi firmate, dati verificati.

### W2 · 21-27 dic — Strumenti e controlli (E0, E1)
- [ ] **P2, P3, P4** Hook, rumore fisso, selezione coppie.
- [ ] **E0** tutti e 5 i controlli passati.
- [ ] **E1** `D_seed`, coppie valide.
- **Gate:** se E0.1 (identità) non è bit a bit, **non si procede**.
- (Settimana corta per le feste: nessuna fretta, ma E0 non si salta.)

### W3 · 28 dic-3 gen — Esperimenti (E2, E3, E4)
- [ ] **E2** patching (parte principale); **E3** skip; **E4** sonde, norma, CKA.
- [ ] **P5** Tabelle e figure (curve `R(layer)` per gruppo; `D_skip(finestra)`; sonda sullo stesso asse).
- **Uscita:** una risposta (sì/no/inconcludente) a H1, H2, H3 con IC.
- **Gate:** se E2 non mostra localizzazione, H1 si scrive come **smentita**: è un risultato valido.

### Dopo
- **Passo 2** (accel): §11-§17, W4-W5.
- **Passo 3** (Csteer / COAST): §18-§25, W6-W8. Usa la metrica `R` del Passo 1 e le corruzioni del Passo 2.

---

## 10. Cosa chiede il corso (README) e dove è coperto

| Richiesta (Track 6 + istruzioni generali) | Dove |
|---|---|
| Fenomeno circoscritto e misurabile | §1 (distanza tra azioni predette), §5 |
| Ipotesi meccanicistica **falsificabile**, dichiarata prima, con cosa la smentirebbe | §4 (soglie e condizioni di smentita) |
| Evidenza **causale**, non solo sonde/attribuzione | E2 (patching), E3 (skip). Le sonde (E4) sono confronto, non prova. |
| Controlli e baseline: componenti casuali, input corrotti, più prompt/esempi | E0.3, E0.4, E2 (controlli), ≥3 task, coppie per episodio |
| Limiti dichiarati; spiegazione parziale onesta | §8 |
| Trappole: mappe d'attenzione o accuratezza di sonda come spiegazione; fenomeno non misurabile; un solo template | Sonde mai usate da sole; metrica in §5; ≥3 task |
| Reference paper da sede ammessa, spiegato e superato | `REFERENCE_PAPER.md` (NeurIPS 2026 da verificare) |
| Il lavoro è una **spiegazione dall'interno, non uno strumento** (Overview Track 6) | Il meccanismo è il **Passo 1** (patching, skip, sonde). Il Passo 2 è un'applicazione di misura (accel come segnale di errore, H4-H5), dichiarata come tale; non pretende di spiegare il modello. |
| Intervento causale con controlli (steering) | Passo 3: controlli casuale ortogonale, CAA, β=0, solo-¬fallimento, "nessun danno" su input puliti (E14) |
| Paper LaTeX 4-8 pagine; repo GitHub riproducibile; slide inglese 10 min con paper + lavoro proprio; dichiarazione sull'uso dell'IA | Da preparare dopo i Passi 2-3; per ora raccogliere figure e tabelle |


---
---

# PASSO 2 — accel: capire in tempo reale se il robot sta sbagliando

## 11. Perché lo introduciamo (i passaggi del ragionamento)

1. **Il problema pratico.** Un robot che sbaglia non lo sa. Per accorgersene servirebbe vedere l'esito, ma l'esito arriva tardi (il task fallisce) oppure richiede un giudice esterno. Ci serve un segnale **che il modello produce mentre agisce**.
2. **Il Passo 1 dice dove sta l'informazione, ma non misura quando va male.** Patching e sonde lavorano su frame registrati, con un riferimento "pulito" da confrontare. In esecuzione quel riferimento non esiste. Serve una misura che si calcoli **da sola, guardando solo il modello**.
3. **Psi0 ha questa misura a costo zero.** L'action expert parte da rumore e in 10 passi lo trasforma in azioni. Se è sicuro, la traiettoria è una **retta a velocità costante** (accel = 0); se è incerto, la traiettoria **si piega**. Le velocità si calcolano comunque per generare l'azione: **zero inferenze in più**. È l'**accel** (Rao et al. 2026) (la ricetta è in VLA-harness, la rifacciamo da zero).
4. **Perché "in tempo reale" è davvero realistico.** Per ogni chiamata (circa ogni mezzo secondo) si calcola un numero da 10 vettori già in memoria, poi un contatore (CUSUM) lo accumula. Nessun modello extra, nessun campionamento ripetuto (la *dispersione* ne richiede almeno 2 in più per chiamata).
5. **Che posto ha nella tesi.** Il Passo 1 è la parte meccanicistica; il Passo 2 è una **misura applicata**: dimostra che dall'interno dell'expert si può leggere, in tempo reale, quando il robot sta sbagliando. Non spiega *perché* l'accel sale; lo si dichiara tra i limiti (§16).
6. **Perché ci servirà dopo.** Nel Passo 3 (steering) serve un *esito denso*: un numero per ogni chiamata che dica "sta andando meglio o peggio" senza dover contare i successi di pochi episodi. L'accel è questo numero.
7. **Due trappole da evitare fin dall'inizio.** (a) Isaac e MuJoCo hanno immagini diverse: se confronto successi Isaac con fallimenti MuJoCo, il segnale potrebbe separarli solo per il *rendering* e non per l'incertezza. Quindi la prova principale usa frame **dello stesso simulatore**, con un disturbo applicato da noi (§13). (b) Un allarme "a fine episodio" non serve a un robot: va misurato anche il **quando** (il ritardo dopo l'inizio del fallimento).

> **Tutto il Passo 2 si fa come se non fosse mai stato fatto.** Non si riprendono né si riverificano risultati precedenti. VLA-harness (`lib/psi0/alarms.py`, `docs/progress.MD`) serve solo come **ricetta**: da lì si copiano le formule e i parametri (prefisso p = 9 di 10 passi, slack c = 0,25, righe = quelle eseguite, α = 0,1), e si guarda come sono state fatte le cose per non reinventarle. I numeri di quel repo **non** entrano nel paper come nostri.

---

## 12. Come funziona accel (le tre parti, da implementare; ricetta in VLA-harness)

| Parte | Cosa fa | Parametri fissati |
|---|---|---|
| **accel** (`accel_signal`) | Per ogni chiamata: `p · Σ‖v_i − v_{i−1}‖ / Σ‖v_i‖` sulle velocità dei primi p passi di denoising, solo sulle righe del chunk che vengono davvero eseguite. Non dipende dalla scala delle azioni. | p = 9 (l'ultimo passo è rumoroso), righe = `action_exec_horizon` |
| **CUSUM** (`cusum`) | Contatore `S_t = max(0, S_{t−1} + accel_t − μ₀ − 0,25σ)`: somma solo l'**eccesso persistente** sopra il livello normale; un picco isolato viene riassorbito. Allarme se `S_t > η`. | c = 0,25 |
| **Soglia conformal** (`conformal_peak_threshold`) | Da M episodi **normali**: μ₀ e σ = media e deviazione di accel; ogni episodio ridotto al picco del suo CUSUM; η = r-esimo picco più piccolo, `r = ⌈(M+1)(1−α)⌉`. Se un nuovo episodio normale è "scambiabile" con quelli di calibrazione, la probabilità di falso allarme è ≤ α. | α = 0,1 → **M ≥ 9** (con meno, la soglia è infinita) |

**Parole nuove:** *campo di velocità* (cosa l'expert predice a ogni passo di denoising), *onset* (la chiamata in cui il fallimento comincia), *falso allarme* (allarme su un episodio normale), *ritardo* (secondi tra onset e allarme), *scambiabile* (episodi normali "tutti dello stesso tipo": è l'ipotesi dietro la garanzia).

---

## 13. Le due ipotesi del Passo 2 (da scrivere in `docs/hypotheses.md` **prima** dei dati)

Si leggono come: **H4 = "se"**, **H5 = "quando"**.

**Setup comune:** calibrazione per task su M episodi normali (Isaac, riproduzione offline: *stopgap* dichiarato, vedi §16), test su episodi **diversi dalla calibrazione**. Tre task come nel Passo 1.

### H4 — Se: l'accel distingue un episodio sbagliato da uno normale, anche a parità di rendering
Test su **corruzioni controllate** di frame Isaac (stessa sorgente, stesso rendering): (a) **disturbo fotometrico** a 3 intensità (luminosità/contrasto/gamma), (b) **istruzione sbagliata** (frame del task A, istruzione del task B). Più, come replica, i **fallimenti naturali MuJoCo** (confondibili con il rendering: non sostengono l'ipotesi da soli).

| | |
|---|---|
| **Supportata se** | Con corruzione media/forte, AUROC per episodio (picco CUSUM) **≥ 0,9**, e con la soglia conformal: **detection ≥ 80%** con **falsi allarmi ≤ 10%** sugli episodi normali tenuti fuori, in **≥ 2 task su 3**. |
| **Smentita se** | AUROC **< 0,75** con corruzione forte nonostante rendering uguale: il segnale era l'artefatto Isaac/MuJoCo. |
| **Inconclusa se** | Funziona solo per un tipo di corruzione, o solo su un task. |

> **Possibile risultato interessante:** *istruzione sbagliata* può **non** alzare l'accel (il modello esegue "con sicurezza" la cosa sbagliata: nel paper di riferimento, π0.5 con attivazioni iniettate segue il programma sbagliato nel 99,6% dei casi). Se succede, è un **limite vero** dell'accel (vede l'incertezza dell'expert, non l'errore del VLM) e va scritto così.

### H5 — Quando: l'allarme scatta poco dopo l'inizio del fallimento (non solo "a fine episodio")
Sapere che un episodio è anomalo non basta: serve sapere *quando* comincia. Qui l'**onset è noto per costruzione**: si prende un episodio normale e **da una chiamata t₀ in poi** si applica la corruzione.

| | |
|---|---|
| **Supportata se** | Mediana del ritardo **≤ 4 chiamate** (circa 2 s) dall'onset, con falsi allarmi ≤ 10% e detection ≥ 80%. |
| **Smentita se** | Mediana del ritardo **> 10 chiamate**, o detection **< 50%**: l'accel dice "anomalo" solo con molto ritardo, quindi **non è un allarme in tempo reale**. |
| **Inconclusa se** | Ritardo molto variabile (IQR > 8 chiamate) e senza una causa riconoscibile. |

---

## 14. Cosa riusare e cosa scrivere

### Ricetta da copiare da VLA-harness (si riscrive e si prova da zero)
| Cosa copiare | Dove guardare |
|---|---|
| Formule di `accel_signal`, `cusum`, `conformal_peak_threshold`, `first_alarm`, `alarm_metrics` (numpy puro) | `lib/psi0/alarms.py` |
| Come il server registra le velocità dell'expert a ogni passo di denoising, `(S, Tp, Da)`, senza cambiare le azioni | `lib/psi0/policy_server.py` (`denoise_velocities`) |
| Segnali di confronto: `dispersion` (K≥2 campioni), `disagreement` (chunk t vs t−1) | `action_signals` |
| Spiegazione dei parametri e della calibrazione | `docs/progress.MD` (sezione accel + CUSUM) |

### Da scrivere
| # | Cosa | Dettagli |
|---|---|---|
| **Q1** | **Registrare le velocità e implementare accel, CUSUM, soglia** | Salvare le velocità dell'expert a ogni chiamata (azioni invariate); scrivere le funzioni in `lib/common`. **Test su dati inventati** (non servono risultati vecchi): velocità su una retta → accel = 0; velocità che si piegano → accel > 0; accel invariante se moltiplico tutte le velocità per una costante; CUSUM assorbe un picco isolato e cresce con un'elevazione persistente; con M < 9 e α = 0,1 la soglia è infinita. |
| **Q2** | **Monitor a flusso** (`AccelMonitor`) | Una chiamata alla volta: `update(velocità) → (accel, S_t, allarme)`; usa solo il passato; μ₀, σ, η fissati prima. **Test:** dà **gli stessi valori** (bit a bit) della versione a lotti sullo stesso episodio. |
| **Q3** | **Integrazione nel server** (opzionale, per la demo) | Il server restituisce `accel`, `cusum`, `allarme` insieme all'azione; **le azioni restano identiche** (come già verificato). Costo da misurare (ms/chiamata). |
| **Q4** | **Controlli "non è un artefatto"** | Baseline banali: (i) solo il numero di chiamata (fase), (ii) norma del chunk predetto. L'accel deve fare meglio di entrambe. |
| **Q5** | **Generatore di corruzioni con onset** | Prende un episodio normale e applica la corruzione dalla chiamata t₀. Livelli fotometrici fissati prima; istruzione sbagliata. |

---

## 15. Esperimenti (E6-E10)

| # | Cosa | Risponde a |
|---|---|---|
| **E6** | **Correttezza**: i test su dati inventati di Q1; **equivalenza flusso = lotti** (Q2); azioni identiche con e senza registrazione delle velocità | Base di tutto |
| **E7** | **Rumore di fondo e calibrazione**: accel dello stesso input con semi diversi; μ₀, σ, η per task; sensibilità a M (5, 9, 20, tutti), p (7-10), c, α | Fiducia nei numeri; limiti della garanzia |
| **E8** | **Corruzioni controllate con onset noto** (fotometriche a 3 intensità + istruzione sbagliata; onset a metà episodio): AUROC, detection, falsi allarmi, **ritardo**; confronto con `dispersion`, `disagreement` e baseline banali (Q4) | **H4, H5** |
| **E9** | **Successi e fallimenti naturali in MuJoCo** (rollout completi nuovi, stesso simulatore e rendering, esito reale): AUROC, detection, falsi allarmi, ritardo dall'onset; confronto anche **dentro lo stesso episodio** prima e dopo l'onset. Qui il confondente di rendering non c'è: è la prova più forte di H4 | H4, H5 |


**Metriche** (come in `alarm_metrics` di VLA-harness): detection rate, falsi allarmi, ritardo (s) dall'onset, AUROC per episodio. IC con bootstrap **sugli episodi**.

---

## 16. Rischi e limiti da dichiarare (Passo 2)

- **Calibrazione "stopgap".** La soglia andrebbe calcolata su successi **in ciclo chiuso**, stesso simulatore e rendering del deployment. Qui si usano riproduzioni offline di episodi Isaac: la garanzia "falsi allarmi ≤ α" è **solo indicativa**.
- **Pochi episodi di calibrazione.** Per α = 0,1 servono M ≥ 9 per task (il paper originale usa 50). Con M piccolo la soglia è instabile: E7 lo quantifica.
- **Rendering vs incertezza.** Mescolare successi Isaac e fallimenti MuJoCo confonde segnale e rendering: si confronta solo **dentro lo stesso simulatore** (corruzioni controllate su Isaac in E8; successi vs fallimenti in MuJoCo in E9).
- **Corruzioni sintetiche ≠ fallimenti veri.** Un'immagine più scura o un'istruzione sbagliata non sono tutti i modi in cui il robot sbaglia. Il risultato vale per quei tipi.
- **"Confident wrong".** L'accel misura l'incertezza dell'expert: un errore del VLM che l'expert esegue con sicurezza può passare inosservato. Va misurato (istruzione sbagliata), non assunto.
- **Nessuna spiegazione del perché.** Il Passo 2 mostra che l'accel segnala l'errore, non quale parte del modello lo produce: il legame col meccanismo del Passo 1 non è testato.
- **Il rumore dell'expert.** L'accel dipende dal rumore iniziale scelto: E7 misura quanto, e il deployment userà rumore casuale.
- **Task diversi, soglie diverse.** Una calibrazione per task (e di nuovo se cambiano horizon, passi di denoising o rendering).
- **Fonte di accel.** Rao et al. 2026 non è il reference paper principale (sede non verificata): si cita come "altra fonte". Grant et al. non trattano il rilevamento.

---

## 17. Calendario del Passo 2 (stima: 2 settimane, dopo il Passo 1)

### W4 · 4-10 gen — Implementazione, test, calibrazione
- [ ] **Q1/E6** implementare accel, CUSUM, soglia e registrazione delle velocità (copiando la ricetta). **Gate:** test su dati inventati tutti passati.
- [ ] **Q2** monitor a flusso + test di equivalenza.
- [ ] **Campagna MuJoCo unica**: generare i rollout completi registrando insieme velocità dell'expert, attivazioni dell'expert (tutti i blocchi, media sui token d'azione, per passo di denoising) e esito. Serve ai Passi 2 e 3. Contare successi/fallimenti per task (§20 del Passo 3). Più gli episodi Isaac di calibrazione.
- [ ] Aggiungere H4-H5 a `docs/hypotheses.md` **prima** di E8.
- [ ] **E7** rumore di fondo, calibrazione, sensibilità.

### W5 · 11-17 gen — Esperimenti
- [ ] **Q5** generatore di corruzioni; **E8** (H4, H5). **E9** (replica MuJoCo).
- [ ] **E10** costo in tempo reale; **Q3** integrazione nel server (se serve per la demo).
- **Uscita:** risposta a H4 (se) e H5 (quando) con IC; una figura "accel e CUSUM nel tempo" con l'onset segnato.
- **Gate:** se H4 è smentita (artefatto del rendering), il Passo 2 si scrive come **risultato negativo onesto** e il Passo 3 non usa l'accel come esito denso.


---
---

# PASSO 3 — Csteer (COAST) su MuJoCo: testare un metodo già dimostrato per trovarne i limiti

## 18. Cosa testiamo e perché (in parole semplici)

**Il metodo.** *COAST* (Miao, Kim, Yang, Ungar, UPenn, arXiv:2605.17144, maggio 2026; la tua analisi è `VLA_corrections.pdf`) corregge un VLA **senza riaddestrarlo**: durante l'esecuzione moltiplica le attivazioni di un layer dell'action expert per `M = (1−β)·I + β·Csteer`.
- **Cos'è `Csteer`.** Una matrice `d×d` costruita da due gruppi di attivazioni: quelle degli episodi **riusciti** e quelle degli episodi **falliti**. Dice, direzione per direzione, "quanto questa direzione è tipica del successo **e non** del fallimento": ≈1 se sì, ≈0 se no. È come un **mixer con una manopola per ogni direzione**: sale il volume di ciò che distingue il successo, scende ciò che è comune o tipico del fallimento.
- **Perché `M` e non `Csteer` da sola.** `Csteer` da sola "taglia" molto. Mescolarla all'identità con `β` piccolo (0,1-0,3) fa un intervento **dolce**: il resto dell'attivazione passa com'era.
- **Cosa dice il paper:** +20 punti di successo in simulazione, +40 su robot reale; il sottospazio decisivo è piccolo (~1% delle dimensioni); i **fallimenti** sono simili tra task diversi (quindi un filtro costruito su un task funziona su un altro); batte vettore singolo (CAA), SAE e LoRA.

**Il nostro obiettivo NON è riprodurlo.** È **testarlo su un modello diverso (Psi0, umanoide)** per capire **dove si rompe e cosa migliorare**:

> *Quali delle affermazioni di COAST reggono su Psi0, e quali condizioni (dati, layer, tipo di errore) le fanno cadere?*

### Scelta di progetto: tutto il Passo 3 si fa **dentro MuJoCo**
In MuJoCo abbiamo episodi **riusciti e falliti, in ciclo chiuso, con lo stesso rendering e un esito reale**: è esattamente il protocollo di COAST. Quindi `Csuccess` e `Cfailure` si costruiscono **solo** da rollout MuJoCo, divisi per esito.
- **Vantaggio:** niente confondente Isaac-contro-MuJoCo (il rendering è lo stesso per le due classi), e si può misurare un vero tasso di successo.
- **Isaac** resta per i Passi 1-2 (frame offline). Nel Passo 3 entra solo come **ablazione facoltativa** (E17): "e se i successi vengono da Isaac?".

**Differenze rimaste rispetto a COAST (i punti dove cercare i limiti):**
| | COAST | Noi (Psi0 in MuJoCo) |
|---|---|---|
| Numero di successi | Pochi bastano (1-3 su 15) | **Da contare** (§20): se sono rari, anche il test costa tanti episodi |
| Expert | π0.5: 18 layer; GR00T: 16; layer scelto ~11/18 | **6 blocchi**: poche scelte di layer (da verificare anche `d`) |
| Etichetta | Esito dell'**episodio** per tutte le sue chiamate | Idem, ma gli episodi falliti durano più a lungo e contengono molta fase "ferma/bloccata": **rischio di confondere fase e correttezza** (H10) |
| Simulatore | Deterministico per seme | **MuJoCo di SIMPLE non è deterministico** tra le run: confronti non appaiati, servono più episodi |
| Corpo | Braccio (LIBERO, MetaWorld, DROID) | Umanoide G1, 1 camera |

**Collegamento coi passi precedenti.** Stessi hook di scrittura (P2), stessa campagna MuJoCo del Passo 2 (E9), stessa `R` del §5 dove serve un riferimento pulito.

---

## 19. Come funziona (le formule, da implementare)

1. **Dati.** Layer `ℓ` dell'expert, **media sui token d'azione** → un vettore `h ∈ R^d` per ogni passo di denoising di ogni chiamata. Impilati: matrice `X` (N × d), una per classe (successo / fallimento).
2. **Conceptor di una classe.** Si **centra** `X` (si toglie la media), `R = X̃ᵀX̃ / N`, e `C = R (R + α⁻² I)⁻¹`. Forma chiusa (< 1 s su CPU). `α` = **apertura**: più grande, più direzioni passano. *Lettura:* per ogni direzione con varianza `λ`, il peso è `λ/(λ+α⁻²)`: alta varianza → ≈1, bassa → ≈0.
3. **Contrastivo.** `Csteer = Csuccess ∧ ¬Cfailure`, con `¬C = I − C` e `A ∧ B = (A⁻¹ + B⁻¹ − I)⁻¹`. Si usa la **pseudo-inversa**.
4. **Applicazione.** Al layer `ℓ*`, per ogni token d'azione `h′ = h Mᵀ`, a **ogni passo di denoising**. Tre varianti: **Global** (stessa `M` per tutti i passi), **Per-step** (una per passo), **Positive-only** (`Csteer = Csuccess`).
5. **Scelta dei parametri senza griglia (il loro metodo):** `ℓ*` = layer con **quota** `q(C) = tr(C)/d` massima (a `α = 10`); `α` tale che la **sovrapposizione** `sim(Cs, Cf) = tr(Cs·Cf)/√(tr(Cs²)·tr(Cf²))` cada in **[0,85; 0,95]**; `β ∈ {0,1; 0,3}`.

**Due punti da controllare nel paper originale:** (a) il conceptor si costruisce su dati **centrati**, ma a inferenza `M` si applica all'attivazione **non centrata**: anche la componente media viene scalata. Si legge in A.9 e si testa con/senza centratura (E17). (b) Quanti vettori `N` per classe e quali passi di denoising entrano in `X` (App. A.7).

---

## 20. Dati: cosa serve e cosa si controlla subito

**Per ogni task (≥ 3, come nei Passi 1-2)** servono rollout MuJoCo completi, etichettati dall'esito. Si dividono **per episodio** in:
- **Insieme di costruzione (fit):** per `Csuccess`, `Cfailure` e per scegliere `ℓ*, α, β`. Semi e condizioni iniziali **diversi** da quelli di test.
- **Insieme di test:** **nuovi** rollout con e senza steering (lo steering si prova in ciclo chiuso: non si può rigiocare un vecchio episodio).

**Verifica da fare in W4, prima di tutto (S0):** per ogni task, quanti **successi** e quanti **fallimenti** abbiamo?
| Situazione | Cosa si fa |
|---|---|
| ≥ 5 successi e ≥ 10 fallimenti per task | Si procede (COAST dichiara che bastano 1-3 successi su 15) |
| Pochi successi (< 5) | Si genera più campagna; nel frattempo si usa **Positive-only** e **solo-¬fallimento** come varianti |
| Successi ≈ 0 su un task | Quel task fa solo da **test di trasferimento** (H9), non da sorgente |

**Quanti episodi di test.** Dipende dal tasso base `p₀` (successo senza steering). Con 30 episodi per condizione l'IC su una differenza è circa ±25 punti: **non basta a vedere +10-15**. Si fissa il numero **dopo** aver misurato `p₀`, con un calcolo di potenza, e si **mettono in comune i task** (un'unica stima con i task come blocchi) per guadagnare potenza.

---

## 21. Le quattro ipotesi del Passo 3 (da scrivere in `docs/hypotheses.md` **prima** dei dati)

Sono **limiti da cercare**, non "COAST funziona". Ognuna ha una condizione che la smentisce.

### H7 — Struttura: il sottospazio che distingue successo da fallimento è piccolo ma non di rango 1, anche in Psi0
Misure: quota `q = tr(Csteer)/d` (numero di autovalori fratto dimensione layer) e quota della prima direzione `μ₁/tr(Csteer)` (quanto una dimensione prevale sulle altre) al layer scelto.
| | |
|---|---|
| **Supportata se** | `q ≤ 0,05` **e** prima direzione `< 0,5` della traccia. Con **etichette rimescolate** (successo/fallimento assegnati a caso agli episodi) `q < 0,01`: la struttura non è un artefatto. |
| **Smentita se** | Prima direzione `≥ 0,8` (rango ~1: basta un vettore, CAA), **oppure** `q ≥ 0,3` (non è a basso rango). |
| **Inconclusa se** | Dipende dal layer in modo non regolare, o il controllo a etichette rimescolate non separa. |

### H8 — Efficacia: lo steering in ciclo chiuso aumenta il successo più dei controlli, senza danneggiare ciò che già funziona
Test su rollout **nuovi** (E15), confronto con β=0 (quindi episodi senza correzione), **ortogonale casuale** (stessi autovalori ma ruotati, serve a capire se alla rete bastava ridurre o aumentare l'intensità del segnale indifferentemente da come lo riduci) e **CAA** (vettore singolo di pari norma, serve solo a verificare che una spinta fissa sempre verso il successo senza tutto il lavoro di filtraggio delle dim comuni non basta).
| | |
|---|---|
| **Supportata se** | Con i task messi in comune (blocchi): `ΔSR ≥ +10 punti` rispetto a β=0 con IC della differenza che esclude 0, **e** IC separato da ortogonale casuale e CAA; **nessun task con calo > 10 punti**. Offline sui frame di episodi **già riusciti** (E14), `D(steered, non-steered) ≤ 2·D_seed`: non rovina ciò che funzionava. |
| **Smentita se** | COAST non batte il controllo ortogonale casuale (IC sovrapposti), **oppure** peggiora i task che avevano `p₀` alto. |
| **Inconclusa se** | L'IC è troppo largo per decidere (potenza insufficiente: va detto, non interpretato). |

### H9 — Trasferimento: un conceptor costruito su altri task migliora un task mai visto
Leave-one-task-out: `Csteer` costruito su due task, provato sul terzo.
| | |
|---|---|
| **Supportata se** | Guadagno sul task nuovo `≥ 0,5 ×` guadagno col conceptor del task stesso, **e** sopra il controllo casuale, in **≥ 2 fold su 3**. |
| **Smentita se** | Il guadagno da trasferimento è `≤` controllo casuale. |
| **Inconclusa se** | Funziona solo tra task "vicini": si riporta senza conclusioni forti con 3 task. |

### H10 — Il confondente specifico di questi dati: **fase del task** contro **correttezza**
Gli episodi falliti sono più lunghi e passano più tempo "bloccati" (robot fermo, non partito), quelli riusciti finiscono presto: `Csteer` potrebbe codificare *in che fase siamo* più che *se sta andando bene*.
Controllo: costruire un `Csteer_fase` **appaiando le chiamate per tempo normalizzato** (stesso punto 0-100% dell'episodio nelle due classi) e confrontarlo con `Csteer` standard. es: se abbiamo un rollout da 10 sec con 10 attivazioni e uno da 20 sec con 20 attivazioni, per il secondo ne prendiamo una ogni 2.
| | |
|---|---|
| **Confondente presente se** | `sim(Csteer, Csteer_fase) < 0,5` **e** `Csteer_fase` migliora di più (o `Csteer` standard non batte il casuale mentre `Csteer_fase` sì). Allora il guadagno di COAST sui nostri dati si legge in parte come "conosce la fase". |
| **Confondente assente se** | `sim ≥ 0,7` e le due versioni rendono quanto. |
| **Inconclusa se** | Valori intermedi: si riportano i numeri senza interpretare. |

> Se H10 risulta vera è un **risultato utile**: indica come migliorare (§24).

---

## 22. Esperimenti (E11-E17, E18 facoltativo)

| # | Cosa | Risponde a |
|---|---|---|
| **E11** | **Correttezza di conceptor e hook** su dati sintetici: autovalori `μ=λ/(λ+α⁻²)`; `¬C=I−C`; `Cs∧¬Cf` simmetrica con autovalori in [0,1]; `β=0` ⇒ azioni **identiche bit a bit**; il controllo ortogonale casuale ha **gli stessi autovalori**; `sim(C,C)=1`; conceptor da etichette rimescolate senza struttura | Base di tutto |
| **E12** | **Raccolta e conteggio** (S0): rollout MuJoCo per task, attivazioni dell'expert, esiti; divisione fit/test per episodio e seme | Dati di tutto il Passo |
| **E13** | **Geometria**: quota `q` per layer, spettro di `Csteer`, prima direzione, `sim(Cs,Cf)` al variare di `α`; versione con **etichette rimescolate**; `Csteer` contro `Csteer_fase` | **H7, H10 (geometria)** |
| **E14** | **Controlli offline sui rollout di test** (nessun nuovo simulatore): (i) separabilità: la proiezione su `Csteer` distingue chiamate di successo da fallimento su episodi **tenuti fuori** (AUROC; **è correlazione, non prova**); (ii) "nessun danno": su frame di episodi riusciti, differenza d'azione con e senza `M` | H7, **H8** (parte "nessun danno") |
| **E15** | **Steering in ciclo chiuso su MuJoCo** (la prova causale): condizioni β=0, COAST Global/Per-step/Positive-only, **ortogonale casuale**, **CAA**, **solo-¬fallimento**, `Csteer_fase`; parametri scelti sul fit col loro metodo geometrico; accel (Passo 2) come misura secondaria | **H8, H10** |
| **E16** | **Trasferimento**: leave-one-task-out in ciclo chiuso | **H9** |
| **E17** | **Sensibilità**: numero di episodi per `C` (1, 3, 5, 15), tutti i 6 blocchi, `α`, `β`, **centratura sì/no a inferenza**, quanti passi di denoising si correggono; **ablazione Isaac**: `Csuccess` da frame Isaac (offline) invece che MuJoCo, per mostrare cosa succede se si mescolano domini | Limiti di H8 |
| **E18** | *(facoltativo, a gate)* **Un miglioramento** scelto in base ai limiti trovati (§24) | Cosa fare dopo |

**Metriche:** tasso di successo con IC bootstrap **sugli episodi** (task come blocchi), `D(steered, non-steered)` sui frame di episodi riusciti, `q`, `μ₁/tr`, `sim`.

> **Attenzione:** l'accel dopo lo steering può **scendere solo perché l'intervento appiattisce le attivazioni**, non perché il robot va meglio. È una misura secondaria, mai da sola.
> **Attenzione 2 (README):** la sonda/separabilità (E14-i) è correlazione. La prova causale è E15.

---

## 23. Cosa riusare e cosa scrivere

| # | Cosa | Dettagli |
|---|---|---|
| **S0** | **Conteggio successi/fallimenti per task** | Prima cosa da fare (§20). |
| **S1** | **Conceptor** (`lib/common/conceptor.py`) | Costruzione, NOT, AND con pseudo-inversa, quota, sovrapposizione, controllo ortogonale casuale, CAA. Numpy puro. Test E11. |
| **S2** | **Hook sul blocco dell'expert** | Moltiplicazione `h Mᵀ` sui token d'azione, a ogni passo di denoising (Global/Per-step). Riusa gli hook di scrittura del Passo 1 (P2); `β=0` identico bit a bit. |
| **S3** | **Registratore delle attivazioni dell'expert** | In VLA-harness `lib/psi0/activations.py` salva `expert_L<i>`; verificare che dia la **media sui token d'azione per passo di denoising**; altrimenti aggiungere. Una **sola campagna** serve Passo 2 (velocità) e Passo 3 (attivazioni). |
| **S4** | **Etichette e fase** | Esito per episodio; tempo normalizzato di ogni chiamata (per `Csteer_fase`). |
| **S5** | **Script di campagna** | Condizioni di E15, seed registrati, tabelle con IC, calcolo di potenza. |

In VLA-harness: `feature/SteeringVecExtraction` (`common/activations.py`) per la raccolta attivazioni; `docs/designDoc.md` (Step 4) per il protocollo di steering con vettore singolo, da adattare a CAA come controllo.

---

## 24. Cosa fare dopo i limiti (E18) — candidati, da scegliere con i dati

Si sceglie **uno**; nessuno si implementa prima.

| Se risulta che… | Si prova… | Perché |
|---|---|---|
| H10 vera (conceptor = fase) | Costruire `Csteer` solo con chiamate **appaiate per fase** o solo dopo l'**onset** del fallimento | Toglie la scorciatoia "fase" |
| H1 del Passo 1 vera (info nei primi layer del VLM) | Steering **nei primi layer del VLM**, sui token `img`, invece che nell'expert | Il Passo 1 dice dove l'informazione è usata |
| H4/H5 del Passo 2 reggono | **Steering attivato dall'allarme accel**: parte solo quando CUSUM scatta | Meno rischio sugli input normali; chiude il cerchio "capire che sbaglia → correggere" |
| Per-step ≫ Global | `M` per passo ma con parametri condivisi, meno dati necessari | Il sottospazio cambia durante il denoising |
| H7 smentita (rango ~1) | CAA basta | Meno dati e parametri |
| Pochi successi disponibili | Positive-only o solo-¬fallimento + conceptor da pochissimi successi | È il regime dove COAST dichiara guadagni maggiori |

---

## 25. Rischi, limiti e calendario del Passo 3

**Rischi e limiti da dichiarare**
- **Pochi successi** (da S0): la costruzione di `Csuccess` può essere instabile; E17 misura l'effetto di `N`.
- **Potenza statistica:** con `p₀` basso o pochi episodi l'IC su ΔSR è largo; potrebbe uscire "inconcludente" e va detto.
- **MuJoCo non deterministico:** il confronto con/senza steering non è appaiato per seme; più episodi, task come blocchi.
- **Etichetta a livello di episodio** su attivazioni per chiamata: le prime chiamate di un episodio fallito possono essere normali (contaminazione); H10 lo affronta in parte.
- **Un solo expert di 6 blocchi, un solo tipo di corpo:** il layer "centrale" del paper potrebbe non applicarsi.
- **COAST non è il reference paper principale** e la **sede non è verificata** (arXiv 2605.17144): "altra fonte". Verificare se è stato accettato in una sede dell'elenco.
- Il corso preferisce un esperimento piccolo e controllato a una griglia enorme: E17 si limita a ciò che serve alle ipotesi.

**Calendario (stima, dopo i Passi 1-2)**
- **W4 (con il Passo 2)** — **S0** + campagna MuJoCo unica con velocità **e** attivazioni dell'expert.
- **W6 · 18-24 gen** — **S1-S4, E11, E12, E13**. *Gate:* E11 passato. Leggere A.9 e A.7 del paper originale.
- **W7 · 25-31 gen** — **E14** e **inizio E15** (condizioni principali: β=0, COAST, ortogonale casuale, CAA).
- **W8 · 1-7 feb** — fine **E15**, **E16**, **E17** ridotta. Scegliere **E18** solo se avanza tempo.
- **W9 · 8-14 feb** — scrittura, repo, slide (paper in inglese, 4-8 pagine). *Se serve, si taglia nell'ordine E18 → E17 → E16 → condizioni secondarie di E15.*
