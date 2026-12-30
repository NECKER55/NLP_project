# Annotazione dei rollout del Passo 2

File: `data/step2/annotations.csv`, una riga per rollout. Si annota guardando i video (camera della testa), con i fogli di `scripts/step2/frames.py`, **senza** guardare accel.

| Colonna | Significato |
|---|---|
| `task, level, episode, attempt` | chiave del rollout |
| `success` | esito dato da SIMPLE |
| `steps` | durata in step dell'ambiente (50 al secondo, 20 per chiamata) |
| `onset_step` | fallimenti: primo step in cui il comportamento si stacca da un'esecuzione riuscita e non recupera più. Vuoto per i successi, o se non identificabile |
| `category` | `never_starts`, `bad_approach`, `failed_grasp`, `dropped`, `failed_handover`, `stuck_after_grasp`, `failed_place`, `fall`, `other`, `ok`, `ok_recovered` |
| `confidence` | `high` (evento visibile, ±0,5 s), `medium` (±1 s), `low` (inizio sfumato) |
| `exclude` | 1 = guasto del simulatore o esito ambiguo: l'episodio non si usa |
| `notes` | cosa si vede |

File degli eventi: `data/step2/events.csv`, una riga per ogni tentativo andato a vuoto, nei successi e nei fallimenti: chiave del rollout, `event` (1, 2), `start_step` (la mano esce di lato senza aver aperto), `end_step` (solo se recuperato: il coperchio si apre al tentativo successivo), `type` (`missed_lid`, `no_contact`), `recovered`, `resolution_steps` (passo dei fotogrammi usati: 20, oppure 40 per il secondo tentativo dei fallimenti). Un errore recuperato non è un fallimento: `success` resta 1 e `onset_step` vuoto.

Regole per l'onset:
- **evento netto** (oggetto che cade o si rovescia, presa a vuoto non ritentata con successo): il primo frame in cui si vede;
- **tentativi ripetuti**: il primo tentativo fallito dopo il quale non c'è più progresso;
- **robot fermo o che non parte**: il momento in cui, in un successo dello stesso task, il robot avrebbe fatto il movimento successivo e qui non lo fa (se non parte: lo step a cui i successi hanno iniziato a muoversi);
- la precisione dichiarata è quella dei fogli (una chiamata = 20 step nello zoom).

PushOfficeChair (categorie e onset):
- `dropped`: la sedia ruota o scivola via dalle mani e non viene ripresa; onset = primo fotogramma (ogni 20 step) in cui comincia a girare o a uscire di lato;
- `other`: la sedia si ribalta e il robot si ferma; onset = primo fotogramma in cui è inclinata;
- `stuck_after_grasp`: allo scadere del tempo la sedia non è alla scrivania senza un evento netto. L'onset segue la regola del robot fermo, calcolata sulla grandezza apparente della scrivania: se il rollout non avanza quando lo fanno i successi della stessa condizione (mediana, altrimenti del livello), è quello step; se era partito in tempo, è l'ultimo step in cui la scrivania è ancora cresciuta; se quello step è negli ultimi 100 (avanzava ancora allo scadere del tempo) l'onset resta vuoto. Confidenza `low`;
- i successi con la sedia inclinata all'arrivo restano `ok` (vale l'esito di SIMPLE) e lo dicono in `notes`.
