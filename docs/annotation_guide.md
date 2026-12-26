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

Regole per l'onset:
- **evento netto** (oggetto che cade o si rovescia, presa a vuoto non ritentata con successo): il primo frame in cui si vede;
- **tentativi ripetuti**: il primo tentativo fallito dopo il quale non c'è più progresso;
- **robot fermo o che non parte**: il momento in cui, in un successo dello stesso task, il robot avrebbe fatto il movimento successivo e qui non lo fa (se non parte: lo step a cui i successi hanno iniziato a muoversi);
- la precisione dichiarata è quella dei fogli (una chiamata = 20 step nello zoom).
