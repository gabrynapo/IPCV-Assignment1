# Rilevamento e classificazione di monete euro

Soluzione per l'**Assignment Module #1** del corso di *Image Processing and Computer Vision* (Università di Bologna).

La pipeline combina **colore, diametro relativo e incisione** con sole tecniche classiche di Computer Vision. Il deliverable autonomo è [assignment_module_one.ipynb](assignment_module_one.ipynb), mantenuto allineato ai moduli Python [improved_detection.py](improved_detection.py) e [multicue_classifier.py](multicue_classifier.py).

## Flusso dei dati

```text
8 reference --> template delle incisioni + calibrazione su 32 varianti (40 campioni)
                                      |
target --> Hough/Lab + _edge_strength --> cerchi --> raffinamento sub-pixel
   |                                                   |
   +--> correzione R/B --> NLM ------> seam_chroma (Lab locale) + step + hue
   |                                                   |
   +--> correzione R/B --> crop -----> shape-based matching (incisione)
                                                       |
                                      famiglia + scala di scena (diametro + incisione)
                                                       |
                                            denominazioni e importi
                                                       |
                                           valutazione con counts.json
```

La calibrazione numerica delle soglie usa esclusivamente le 8 immagini di `reference_set` e le loro 32 perturbazioni sintetiche, senza leggere `counts.json`. Le annotazioni manuali vengono aperte solo nella Sezione 7, al termine delle predizioni.

## 1. Rilevamento

[improved_detection.py](improved_detection.py) combina più stadi dal più selettivo al più permissivo:

- **Hough Gradient ALT** sull'immagine filtrata con filtro gaussiano (`param2=0.85`);
- **segmentazione Lab** rispetto al colore dello sfondo stimato lungo il bordo dell'immagine, con opening/closing morfologici e filtri su area, raggio e fill ratio;
- **Hough dopo filtro mediano**, per preservare bordi scuri attenuati dal blur gaussiano;
- **controllo del bordo (`_edge_strength`)**: verifica in 72 settori angolari il contrasto Lab tra fascia interna ed esterna del cerchio (almeno il 75% del contorno deve superare la soglia), filtrando falsi cerchi su texture e ombre;
- **Hough permissiva di recupero**, accettata solo se supera lo stesso controllo del bordo;
- **soppressione dei duplicati** (`_is_new`) in base alla distanza tra i centri.

Il detector opera sulle immagini come memorizzate su disco (prima dello swap R/B), poiché sfrutta il contrasto con lo sfondo e non la tinta; i limiti sui raggi derivano dai raggi misurati sulle reference (`58–98 px` su immagini `960×720` H×W).

## 2. Correzione dei canali e denoising

Nel dataset fornito, le immagini del target hanno i canali rosso e blu scambiati rispetto alle reference (già corrette). La pipeline scambia R e B **solo sul target** (`SWAP_TARGET_RB = True`, reversibile e disattivabile per dataset con canali standard).

La stima del rumore secondo Immerkær mostra `σ ≈ 0,48` sulle 8 reference (`0,32–0,57`) e `σ ≈ 16,88` sulle 142 immagini target (`16,73–18,71`). La Sezione 4.2 del notebook include una cella diagnostica che verifica numericamente e visivamente sia lo scambio R/B (`R - B` medio sul rame: `+56,5` su reference `5cent`, `-51,9 -> +51,9` su `image_1.jpg`) sia l'effetto del filtro Non-Local Means (`σ` da `~17` a `0,74`).

- Il **ramo colore** usa Non-Local Means con forza adattata al rumore stimato (limitata in `[3, 25]`).
- Il **ramo incisione** usa i crop con canali corretti ma non denoisati, per non sfocare i tratti sottili dei rilievi.

Le immagini filtrate sono salvate in `.cache/coin_nlm/` con chiave legata a contenuto, dimensioni, versione del preprocessing e versione di OpenCV.

## 3. Raffinamento geometrico

I cerchi iniziali del detector sono approssimati al pixel (errore sul raggio fino a ~15%), mentre tagli vicini della stessa famiglia differiscono solo del 9–15% in diametro. Per questo ogni cerchio viene raffinato:

- misura del gradiente su 180 raggi radiali in una fascia ±15% del raggio iniziale (passo `0,25 px`) con interpolazione parabolica sub-pixel;
- stima robusta del centro via minimi quadrati iterativi (escludendo il 20% dei residui maggiori);
- stima del **raggio esterno**: su ogni direzione si seleziona il bordo più esterno oltre metà del massimo gradiente radiale (evitando lo spigolo interno del bordino rialzato delle monete euro) e si prende la mediana sui 180 raggi.

## 4. Colore, bimetalliche e filtraggio moneta/non-moneta

Le feature cromatiche sono misurate in due modi complementari:

- **Separazione bimetalliche (`seam_chroma`)**: mediana su 72 settori radiali della distanza cromatica CIELAB `(a*, b*)` tra banda interna (`0,45–0,63 r`) e anello esterno (`0,76–0,88 r`) attraverso la giunzione nucleo/corona (`~0,70 r` per 1 €, `~0,73 r` per 2 €), calcolata sull'immagine denoisata **senza** bilanciamento del bianco. Il confronto locale settore per settore resiste a riflessi direzionali e sfondi colorati; la soglia calibrata sulle sole reference è `6,52`.
- **Distinzione 1 € vs 2 € (`step`)**: differenza non clippata (`float32`) tra calore cromatico del nucleo e della corona dopo bilanciamento di von Kries rispetto allo sfondo libero (`step > 0` → `2euro`, `step <= 0` → `1euro`).
- **Famiglia rame vs oro (`hue` circolare + incisione)**: l'angolo di tinta nel piano Lab bilanciato `(a*, b*)` è convertito in evidenza continua sul semipiano caldo:
  `sin(Δθ) · max(0, cos(Δθ)) / (sin(gap) · cos(gap))`
  (che evita il wrap-around di `arctan2` a `±π` e si annulla per dominanti fredde/desature) e sommato all'evidenza di incisione `(miglior template oro − miglior template rame) / shape_margin`, entrambi in unità calibrate sulle reference.
- **Filtraggio moneta/non-moneta**: affidato esclusivamente al controllo del bordo `_edge_strength` del detector. Un filtro secondario basato sulla distanza cromatica dallo sfondo (`surface_threshold`) è stato testato in fase di sviluppo e scartato perché eliminava 0 falsi positivi scartando una moneta reale da 10 cent in `image_43.jpg`.

## 5. Incisione: shape-based matching

Ogni moneta viene normalizzata in un crop `192×192` con raggio nominale `80 px` e maschera interna che esclude bordo e sfondo. Per ciascuna delle 8 reference (tutte sul lato comune / rovescio) si estraggono fino a 256 control point con Canny adattivo e direzioni Sobel, pre-ruotati ogni 3° (120 orientamenti) e valutati su 9 traslazioni (±3 px) massimizzando la media di `|cos Δφ|` tra le direzioni dei gradienti (invariante a inversioni luce/ombra, luminosità e contrasto).

## 6. Scala di scena e fusione dei segnali

Tutte le monete di una foto giacciono sullo stesso piano rispetto alla camera, quindi un unico fattore `pixel/mm` deve spiegare i diametri fisici ufficiali dell'euro. Per ogni scala candidata ciascuna moneta seleziona il taglio della propria famiglia che minimizza:

- **costo diametro**: `(errore logaritmico / unità logaritmica fra diametri adiacenti)²`;
- **costo incisione**: `(miglior punteggio nella famiglia − punteggio del taglio) / shape_margin`.

Vince la scala a costo totale minimo. Su coppie ambigue per solo rapporto di diametri (es. `{1, 2}` vs `{2, 5}` cent, rapporti `1,15` vs `1,13`) l'incisione disambigua la scala; con una sola moneta la scala è esatta per qualunque taglio e decide l'incisione.

## Calibrazione e protocollo

Tutte le soglie numeriche del classificatore (`bimetal_threshold = 6,524`, `gold_hue_threshold_rad = 0,983`, `hue_half_gap_rad = 0,191`, `shape_margin = 0,101`) derivano solo dalle **8 reference originali + 32 varianti sintetiche = 40 campioni**, con hash SHA-256 registrati nel manifest `multicue_evaluation.json`.

Le scelte progettuali (parametri del detector, raggio esterno, `seam_chroma` locale, scala di scena, combinazione colore+incisione, rimozione di `surface_threshold`) sono state guidate in fase di sviluppo confrontando alternative sul target annotato in `counts.json`: le metriche riportate descrivono quindi il dataset di sviluppo e non costituiscono un test indipendente.

## Metriche e risultati

La Sezione 7 del notebook riporta metriche, ablazioni, matrice di confusione e analisi degli errori sulle annotazioni manuali (`counts.json`, 142 foto per il conteggio, 136 foto senza monete `unknown` per le denominazioni).

### Riepilogo finale

| Metrica | Risultato |
|---|---:|
| Accuracy conteggio (`142` foto) | **98,59% (`140/142`)** |
| MAE conteggio | **0,014** |
| Accuracy profili denominazioni (`136` foto) | **57,35% (`78/136`)** |
| Micro-F1 denominazioni (`136` foto) | **75,56%** (`238` match) |
| Valore su 136 foto annotate | **128,66 €** predetti vs **133,60 €** annotati (**−3,7%**) |
| Importo totale su 142 foto (`Total Amount`) | **130,290 €** |

### Ablazioni (stessi 330 cerchi rilevati)

| Indizi | Conteggio esatto | Profilo esatto | Micro-F1 |
|---|---:|---:|---:|
| Solo incisione | `140/142 (99%)` | `47/136 (35%)` | `56,2%` |
| Colore + incisione | `140/142 (99%)` | `60/136 (44%)` | `67,0%` |
| Colore + diametro | `140/142 (99%)` | `75/136 (55%)` | `73,3%` |
| **Pipeline completa** | **`140/142 (99%)`** | **`78/136 (57%)`** | **`75,6%`** |

### Principali osservazioni dagli errori
- **Conteggio**: solo 2 foto con errore sul totale (`image_57`, `image_79`, cerchio su sfondo texturizzato), più 1 compensazione in `image_55` (1 € parzialmente occlusa persa + 1 falso cerchio sullo sfondo).
- **Bimetalliche**: `43` predette contro `48` annotate per `1euro` (`−5,00 €`) e `28` contro `28` per `2euro` (`+0,00 €`).
- **Confusione intra-famiglia**: gli errori più frequenti riguardano tagli adiacenti (`5cent -> 2cent` 10, `1cent -> 2cent` 8, `50cent -> 20cent` 5), dovuti a differenze di diametro ridotte (9–15%), prospettiva/inclinazione, scene con poche monete e facce nazionali (dritto) assenti dal `reference_set`.

## Dati e dipendenze

```text
coin_dataset/
  reference_set/  # 1cent.jpg, 2cent.jpg, 5cent.jpg, 10cent.jpg,
                  # 20cent.jpg, 50cent.jpg, 1euro.jpg, 2euro.jpg
  target_set/     # image_1.jpg ... image_142.jpg
counts.json       # annotazioni manuali usate solo nella sezione 7
```

Dipendenze: Python 3, OpenCV (`cv2`), NumPy e Matplotlib (nessun modello di deep learning, né SciPy/PyTorch/scikit-learn).

## Esecuzione e verifica

Dalla cartella del progetto, con l'ambiente virtuale `.venv`:

```powershell
# Esecuzione headless del notebook (aggiorna output, figure, results_improved.txt e multicue_evaluation.json)
.\.venv\Scripts\python.exe execute_notebook.py

# Test di regressione e parità tra assignment_module_one.ipynb e i moduli Python
.\.venv\Scripts\python.exe -m unittest discover -s test -v
```

> **Nota:** `build_final_notebook.py` è uno script legacy della generazione iniziale e non va eseguito sul deliverable finale (`assignment_module_one.ipynb`), poiché sovrascriverebbe le revisioni successive.

## File principali

| File | Ruolo |
|---|---|
| `assignment_module_one.ipynb` | Deliverable autonomo completo di spiegazioni, output e visualizzazioni |
| `multicue_classifier.py` | Modulo di classificazione e calibrazione sulle reference (in parità con il notebook) |
| `improved_detection.py` | Modulo detector delle monete (in parità con il notebook) |
| `execute_notebook.py` | Esegue tutte le celle del notebook e salva output e figure |
| `test/test_reference_classifier.py` | 11 test di regressione geometrici, fotometrici, metriche e parità notebook/moduli |
| `results_improved.txt` | Report testuale degli importi nel formato richiesto dalla traccia |
| `multicue_evaluation.json` | Manifest con hash SHA-256, soglie calibrate, metriche, ablazioni e diagnostica per moneta |
| `counts.json` | Annotazioni manuali per valutazione e analisi errori |
| `track_assignment_module_one.ipynb` | Testo ufficiale dell'assignment |

## Collegamento alle slide del corso e limiti

- **Metodi coperti nelle slide P1**: proiezione prospettica e rapporti di lunghezza planari `l = L·f/z` (`IPCV_P1L1_image.pdf`), filtri gaussiano, mediano e **Non-Local Means** (`IPCV_P1L2_spatialfiltering.pdf`), Sobel/gradienti/Canny (`IPCV_P1L3_edgedet.pdf`), trasformata di Hough e shape-based matching con direzioni ai control point (`IPCV_P1L5_InstDet.pdf`).
- **Tecniche classiche aggiuntive**: normalizzazione cromatica (von Kries), spazio colore CIELAB, morfologia matematica, raffinamento sub-pixel del cerchio e ottimizzazione globale della scala di scena.
- **Limiti noti**: una sola reference per classe copre il solo rovescio comune e non i dritti nazionali; sfondi fortemente colorati (es. `image_79`) possono alterare il bilanciamento di von Kries per i singoli metalli; monete parzialmente occluse o inclinazioni prospettiche restano difficili su scene con poche monete.
