# Rilevamento e classificazione di monete euro

La soluzione corrente combina **colore, diametro relativo e incisione** con tecniche
classiche di Computer Vision. Il punto di ingresso autonomo è
[coin_assignment_final.ipynb](coin_assignment_final.ipynb), generato da
`build_final_notebook.py` a partire dai moduli `improved_detection.py` e
`multicue_classifier.py`.

## Flusso dei dati

```text
8 reference --> template delle incisioni + calibrazione su 32 varianti
                                      |
target --> Hough/Lab --> cerchi --> raffinamento sub-pixel
   |                                  |
   +--> correzione R/B --> NLM ------> colore e confronto con sfondo
   |                                  |
   +--> correzione R/B --> crop -----> shape matching
                                      |
                         famiglia + diametro di scena + design
                                      |
                            denominazioni e importi
                                      |
                            valutazione con counts.json
```

La calibrazione è eseguita prima delle predizioni e non legge `counts.json`.
Le annotazioni vengono aperte solo dopo aver processato l'intero target set.

## 1. Rilevamento

[improved_detection.py](improved_detection.py) mantiene il detector della baseline
salvata nel precedente notebook:

- Hough Gradient ALT dopo filtro gaussiano;
- segmentazione Lab rispetto allo sfondo stimato dai bordi dell'immagine;
- opening/closing e filtri su area, raggio e riempimento dei contorni;
- una Hough dopo filtro mediano e una Hough permissiva di recupero;
- fusione dei centri duplicati e verifica del contrasto Lab interno/esterno
  al bordo in 72 settori.

Il detector opera sull'immagine memorizzata, come nella baseline. Le nuove
correzioni fotometriche alimentano i rami successivi. I raggi delle reference
contribuiscono a determinare l'intervallo delle dimensioni cercate.

## 2. Correzione dei canali e rumore

Il target di questo assignment presenta rosso e blu scambiati. La pipeline
inverte questi due canali **solo nel target**; le reference sono già corrette.
Questa è un'assunzione specifica del dataset, non una correzione universale.
Usare `SWAP_TARGET_RB = False` nel notebook per immagini con canali corretti.

Per misurare colore e bordo si applica Non-Local Means. La forza del filtro
deriva da una stima del rumore della singola immagine, limitata all'intervallo
3–25. La stima può risentire di texture fini: non è una misura perfetta del rumore.

Per l'incisione si usa il crop originale con i canali corretti: un denoising
forte può cancellare proprio i dettagli necessari al matching.

Le immagini filtrate sono memorizzate in `.cache/coin_nlm/`. La chiave comprende
contenuto dell'immagine, dimensioni, versione del preprocessing e versione
OpenCV; cambiando questi dati la cache viene invalidata.

## 3. Raffinamento geometrico

Si misura il gradiente lungo 180 direzioni radiali, cercando il bordo in una
fascia del ±15% rispetto al raggio iniziale, con campioni ogni 0,25 pixel.
L'interpolazione parabolica del picco consente una posizione sub-pixel.

Un fit ai minimi quadrati stima centro e raggio, escludendo iterativamente
il 20% dei residui maggiori. Gli aggiornamenti troppo lontani dalla circonferenza
iniziale vengono rifiutati.

Il raggio finale non usa il gradiente più forte: le monete euro hanno un bordino
rialzato, e il suo spigolo interno spesso domina. Per ogni raggio si prende il
bordo più esterno che supera metà del massimo del raggio stesso; il raggio della
moneta è la mediana su 180 direzioni, robusta a dentellature, ombre e monete a
contatto. La geometria resta in virgola mobile durante
classificazione e misura; viene arrotondata soltanto per il report grafico.

## 4. Colore e controllo moneta/non-moneta

Dai pixel esterni alle monete si stima il colore dello sfondo per normalizzare
i canali. Si confrontano poi nucleo e corona:

- la differenza di calore cromatico identifica le monete bimetalliche;
- il suo segno distingue il nucleo dorato dei 2 euro dal nucleo argenteo di 1 euro;
- l'angolo dei canali Lab `atan2(b*, a*)` misura quanto la moneta tende al rame o all'oro.

Le soglie cromatiche sono scelte massimizzando l'accuracy bilanciata sulle
reference e sulle loro varianti. La famiglia restringe il matching ai tagli
compatibili: rame {1, 2, 5 cent}, oro {10, 20, 50 cent} oppure una bimetallica.

La tinta da sola non basta: sfondi colorati falsano il bilanciamento del bianco,
e monete ossidate o sottoesposte hanno poco colore misurabile. La famiglia
rame/oro somma quindi due evidenze indipendenti:

- colore: `(angolo Lab - soglia) / metà distanza fra le tinte medie delle famiglie`;
- incisione: `(miglior template oro - miglior template rame) / margine shape`.

L'incisione è un buon indizio di famiglia perché 1, 2 e 5 cent condividono
il rovescio, così come 10, 20 e 50 cent. Entrambe le unità derivano dalle
reference; la scelta di combinare i due indizi è stata invece fatta confrontando
i risultati sul target annotato.

Un candidato viene scartato se **sia nucleo sia corona sono troppo simili allo
sfondo libero** in luminosità e cromaticità. La soglia è un quarto del quinto
percentile dei contrasti delle reference perturbate. Questa regola è conservativa
e non equivale a un classificatore binario validato su negativi indipendenti.

## 5. Incisione: shape-based matching

Ogni crop viene campionato con centro e raggio sub-pixel in una griglia 192×192,
con raggio nominale della moneta pari a 80 pixel. Una maschera interna esclude
il bordo e lo sfondo dai control point.

Per ogni reference si estraggono fino a 256 punti di bordo con Canny adattivo.
Si memorizzano posizione e direzione Sobel, provando:

- 120 rotazioni, una ogni 3°;
- nove traslazioni nel vicinato di ±3 pixel;
- il valore assoluto del coseno fra le direzioni dei gradienti.

Il valore assoluto rende il confronto resistente all'inversione luce/ombra dei
rilievi. I punti target con gradiente debole non contribuiscono al punteggio.
Il massimo sulle pose produce un punteggio per ciascuna denominazione.

## 6. Diametro e fusione dei segnali

Si cerca un unico fattore pixel/mm per tutte le monete della fotografia,
usando i diametri fisici dell'euro. Le associazioni tra raggio misurato e
denominazioni ammesse propongono scale candidate. Si sceglie la scala con
somma minima degli errori logaritmici quadratici dei diametri.

Per ogni scala candidata ogni moneta sceglie il taglio della sua famiglia che
minimizza la somma di due costi:

- diametro: `(errore logaritmico / metà distanza logaritmica media fra tagli vicini)²`;
- incisione: `(miglior template della famiglia - template del taglio) / margine shape`.

Si sceglie la scala con costo totale minimo. Il fit comune è importante perché
con sole monete di rame le assegnazioni 1/2/5 e 2/5/... hanno rapporti di
diametro quasi uguali: l'incisione di tutte le monete della scena vota contro
la scala sbagliata. Il margine deriva dal 95° percentile delle differenze tra
template errati nelle varianti reference; l'unità del diametro deriva solo dai
diametri ufficiali.

Con una sola moneta ogni scala spiega il diametro perfettamente, quindi decide
l'incisione all'interno della famiglia.

## Calibrazione e protocollo

Per ogni reference si usano l'immagine pulita e quattro varianti sintetiche
con rumore, variazioni cromatiche, luminosità, rotazione e traslazione:
**8 originali + 32 varianti = 40 campioni**.

Il manifest registra gli hash SHA-256 dei pixel reference, le soglie ottenute,
la correzione dei canali e l'accuracy del design sui campioni di calibrazione.
Quest'ultima non misura la capacità di generalizzare a monete diverse.

Le soglie numeriche del classificatore non sono selezionate sulle annotazioni
target. Le scelte di progetto (parametri del detector, raggio sul bordo esterno,
scala di scena, incisione nella decisione rame/oro, intervallo della Hough di
recupero) sono state invece fatte confrontando alternative sul target annotato.
I risultati descrivono quindi il dataset su cui il metodo è stato sviluppato:
sono ottimistici e non costituiscono un test indipendente.

## Metriche e risultati

La sezione 7 del notebook riporta metriche, ablazioni, matrice di confusione
e analisi degli errori.

| Metrica | Pipeline corrente |
|---|---:|
| Accuracy conteggio | 97,89% (139/142) |
| Accuracy profili denominazioni | 52,21% (71/136) |
| Micro-F1 denominazioni | 70,91% |
| Valore sulle 136 immagini annotate | 106,33 € predetti, 133,60 € annotati |

Quasi tutta la differenza di valore viene dalle monete da 1 € e 2 € che non
superano il test bimetallico e finiscono tra i centesimi. Il problema
moneta/non-moneta rimane aperto.

Definizioni:

- **Count accuracy**: immagini con numero di monete esatto / immagini valutate.
- **Count MAE**: errore assoluto medio del conteggio.
- **Denomination accuracy**: immagini con l'intero profilo delle otto
  denominazioni corretto / immagini con denominazioni note.
- **Micro-F1**: `2 × matched / (predicted + actual)`, dove per ciascuna immagine
  e denominazione `matched` è il minimo tra conteggio predetto e reale.

Le sei immagini con monete `unknown` sono escluse dalle metriche di denominazione.
Si valutano 142 immagini per il conteggio e 136 per i profili.
Le annotazioni non hanno coordinate: il micro-F1 misura corrispondenze tra
conteggi, non l'identità della singola moneta localizzata.

Il report delle ablazioni confronta design da solo, colore+design,
colore+diametro e fusione completa sugli stessi crop accettati. Non modifica
alcuna soglia calibrata, ma durante lo sviluppo ha guidato la scelta degli indizi.

## Dati e dipendenze

```text
coin_dataset/
  reference_set/  # 1cent.jpg, 2cent.jpg, 5cent.jpg, 10cent.jpg,
                  # 20cent.jpg, 50cent.jpg, 1euro.jpg, 2euro.jpg
  target_set/     # image_1.jpg ... image_142.jpg
counts.json      # necessario solo per la valutazione
```

Dipendenze: Python, OpenCV, NumPy e Matplotlib. Il nuovo codice non richiede SciPy,
PyTorch o scikit-learn. Per l'apertura interattiva del notebook serve Jupyter.

## Esecuzione

Dalla cartella del progetto, con l'ambiente locale già disponibile:

```powershell
# Ricostruzione del notebook dai moduli: sostituisce il file e azzera gli output
.\.venv\Scripts\python.exe build_final_notebook.py
.\.venv\Scripts\python.exe execute_notebook.py

# Test di regressione e parità tra notebook e script
.\.venv\Scripts\python.exe -m unittest discover -s test -v
```

Il notebook produce `results_improved.txt` e `multicue_evaluation.json`,
che contiene metriche, ablazioni, calibrazione e decisioni dei crop.
Per visualizzare altre immagini modificare `IMAGES_TO_SHOW`.

## File principali

| File | Ruolo |
|---|---|
| `coin_assignment_final.ipynb` | Soluzione autonoma con output e visualizzazioni |
| `multicue_classifier.py` | Classificazione e calibrazione sulle reference |
| `improved_detection.py` | Detector delle monete |
| `build_final_notebook.py` | Incorpora i moduli nel notebook |
| `execute_notebook.py` | Esegue il notebook e salva output e figure |
| `test/test_reference_classifier.py` | Controlli geometrici, fotometrici, metriche e parità notebook/moduli |
| `counts.json` | Annotazioni manuali per la valutazione |
| `track_assignment_module_one.ipynb` | Testo ufficiale dell'assignment |

Le versioni precedenti (vecchia pipeline SIFT, baseline ZNCC, script di
benchmark) restano nella storia git o sono state rimosse.

## Collegamento alle slide e limiti

Hough e shape-based matching si collegano a `IPCV_P1L5_InstDet.pdf`
(pp. PDF 9–12, 21); Sobel/Canny a P1L3; filtri gaussiano/mediano a P1L2.
Non-Local Means, fit sub-pixel, normalizzazione cromatica e vincoli sui diametri
sono estensioni classiche, non presentate come metodi esplicitamente verificati
nelle slide P1.

Una sola reference non copre tutte le facce nazionali e le condizioni di usura.
Il colore risente di sfondi non neutri; il diametro può essere ambiguo e dipende
dall'approssimazione di scala comune; sovrapposizioni e sfondo circolare possono
ancora ingannare il detector. Questi limiti restano anche quando i test del
codice passano.
