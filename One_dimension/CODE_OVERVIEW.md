# Quantum CV FNO — Burger1D: Overview del Codice

## Panoramica generale

Il progetto confronta tre varianti di **Fourier Neural Operator (FNO)** per la soluzione supervisionata di equazioni differenziali alle derivate parziali in 1D:

| Variante | Script principale | Modello | Layer spettrale |
|---|---|---|---|
| **FNO Classico** | `FNO_classical.py` | `Net1d` | `SpectralConv1d` |
| **Q-FNO (Qubits)** | `FNO_qubits.py` | `QNet1d` | `OrthoExpSpectralConv1dFast` |
| **CV-FNO (Qumodes)** | `FNO_qumodes.py` | `CVNet1d` | `OrthoExpSpectralConv1dCV` |

Problemi supportati (flag CLI): `--burger` (default), `--burger-shock`, `--heat`, `--kuramoto`.

---

## Struttura dei file

```
Burger1D/
├── get_parameters.py        # Iperparametri e percorsi condivisi
├── models.py                # Definizione delle tre reti (Net1d, QNet1d, CVNet1d)
├── orthogonal.py            # Layer spettrali quantistici (Qubit e CV)
├── utilities3.py            # MatReader, LpLoss, normalizzatori
├── FNO_classical.py         # Training + test del FNO classico
├── FNO_qubits.py            # Training + test del Q-FNO
├── FNO_qumodes.py           # Training + test del CV-FNO
├── plot_comparison.py       # Confronto loss, risoluzione, parametri, attivazioni
├── generate_heat1d_dataset.py
├── generate_ks1d_dataset.py
├── data_Burger/             # Dataset equazione di Burgers
├── data_Heat/               # Dataset equazione del calore
├── data_KS/                 # Dataset equazione di Kuramoto-Sivashinsky
├── model/                   # Modelli salvati (torch.save)
├── loss/                    # CSV delle loss per ogni esperimento
└── images/                  # Plot di confronto e predizioni
```

---

## Flusso principale (comune ai tre script di training)

### 1. Configurazione (`get_parameters.py`)

Unico punto di verità per tutti gli iperparametri. Viene importato con `from get_parameters import *`.

```
Parametri chiave:
  ntrain = 100,  ntest = 20
  full_res = 8192,  sub = 16  →  s = 512  (risoluzione di training)
  batch_size = 10,  epochs = 300,  lr = 0.001
  width = 64  (canali interni)
  modes = 4   (modi Fourier per FNO e Q-FNO)
  n_fft = 4   (equivalente per CV-FNO)
```

Il problema viene selezionato da `sys.argv` tramite argparse; da esso derivano automaticamente i percorsi dei dati, dei modelli e delle loss.

---

### 2. Caricamento dati

```python
dataloader = MatReader(data_path)          # legge .mat (v5 o HDF5/v7.3)
x_data = dataloader.read_field('a')[:,::sub]   # condizione iniziale
y_data = dataloader.read_field('u')[:,::sub]   # soluzione target

# Aggiunta della griglia spaziale come secondo canale
grid = np.linspace(0, 2π, s)              # (s,)
x_train = cat([u0, grid], dim=2)          # (ntrain, s, 2)
```

L'input a ogni modello è sempre `(B, N, 2)`: valore della funzione + coordinata spaziale.

---

### 3. Architettura dei modelli (`models.py`)

Tutti e tre i modelli seguono la stessa struttura **SimpleBlock1d**:

```
Input (B, N, 2)
    │
    ▼
fc0: Linear(2 → width)          # lifting ai canali interni
    │  permute → (B, width, N)
    ▼
[×4] FNO Layer:
    ├─ conv_i(x)  ← layer spettrale (vedi sotto)
    └─ w_i(x)     ← Conv1d(width, width, kernel=1)  (bypass locale)
    →  BN + ReLU
    │  permute → (B, N, width)
    ▼
fc1: Linear(width → 128) + ReLU
fc2: Linear(128 → 1)
    │  squeeze(-1)
    ▼
Output (B, N)
```

---

### 4. Layer spettrali (`orthogonal.py`)

#### FNO Classico — `SpectralConv1d`
Pesi complessi liberi `(Cin, Cout, modes)`:
```
x → rfft → moltiplicazione complessa sui primi m modi → irfft
```

#### Q-FNO — `OrthoExpSpectralConv1dFast`
Il peso spettrale è una **matrice ortogonale** `Q = exp(A)` con `A` antisimmetrica:
- `M = d(d-1)/2` parametri reali (`thetas`) costruiscono `A`
- `Q` si applica separatamente a parte reale e immaginaria dello spettro
- Opzione `share_across_freq`: un solo `Q` per tutti i modi (più leggero)
- **Filtro passa-basso** identico al FNO classico: solo i primi `modes` modi

**Vantaggio**: drastica riduzione dei parametri rispetto ai pesi complessi liberi.

#### CV-FNO — `OrthoExpSpectralConv1dCV`
Ispirato ai **circuiti Gaussiani per variabili continue** (CV quantum computing):

```
Encoding:   X = rfft(λ · x)          λ = exp(log_lam) — scaling TMS

Circuito:   Z_out = D_R1 · O1 · X · O2ᵀ · D_R2
            dove:
              O1: ortogonale (d,d) sui canali  — interferometro R1
              O2: ortogonale (K,K) sui modi    — interferometro R2
              D_R1 = diag(exp(squeeze_R1))     — squeezing sui canali
              D_R2 = diag(exp(squeeze_R2))     — squeezing sui modi

Canale lossy: η(k) = exp(-k²/(2σ²))   — attenua le alte frequenze
              (modella un bosonic loss channel; σ = (K/4)·exp(log_σ))

Output:     y = irfft(η · Z_out)
```

Parametri totali del layer CV: `log_lam` (1) + `thetas1` (M1) + `thetas2` (M2) + `squeeze_R1` (d) + `squeeze_R2` (K) + `log_sigma` (1).

---

### 5. Training loop

Identico nei tre script:

```
per ogni epoch:
    per ogni batch (x, y):
        out = model(x)
        loss = LpLoss_relativa(out, y)   # L2 relativo
        loss.backward()
        optimizer.step()

    scheduler.step()   # StepLR: lr /= 2 ogni 100 epoch

    valutazione su test set (no_grad)
    log: Train MSE, Train L2, Test L2
```

**Loss**: `LpLoss` con `size_average=False` calcola la norma L2 relativa per campione, poi somma sul batch. Le metriche finali sono normalizzate per `ntrain` / `ntest`.

---

### 6. Salvataggio e output

Dopo il training ogni script:
1. Salva la loss history in `loss/<tag>/loss.csv`
2. Salva il modello in `model/<tag>` (via `torch.save`)
3. Fa un forward pass su tutti i campioni di test
4. Salva le predizioni in `images/<ProblemLabel>/<problem>_test.mat`
5. Plotta ground truth / predizione / errore per il campione `index=2` → `images/<ProblemLabel>/<problem>_test_first.png`

---

### 7. Confronto e analisi (`plot_comparison.py`)

Script standalone (richiede modelli già addestrati). Genera tre figure:

| Figura | Contenuto |
|---|---|
| `comparison_loss_resolution.png` | Loss curve + L2 vs risoluzione (2⁹..2¹³) |
| `parameter_count_comparison.png` | Bar chart del numero di parametri |
| `spectral_modes_comparison.png` | Heatmap `│Ẑ′_k│` per i 3 modelli (log-scale) |

Il test a risoluzioni diverse (super-resolution) viene fatto subsampando il dataset a piena risoluzione (8192 punti) e passandolo direttamente ai modelli addestrati a 512 punti — sfrutta la natura resolution-invariant dell'FNO.

---

## Dipendenze tra i file

```
get_parameters.py
    └── importato da: FNO_classical.py, FNO_qubits.py,
                      FNO_qumodes.py, plot_comparison.py

utilities3.py  (MatReader, LpLoss)
    └── importato da: tutti e 4 gli script sopra

orthogonal.py  (OrthoExpSpectralConv1dFast, OrthoExpSpectralConv1dCV)
    └── importato da: models.py, plot_comparison.py

models.py  (Net1d, QNet1d, CVNet1d)
    └── importato da: FNO_classical.py, FNO_qubits.py,
                      FNO_qumodes.py, plot_comparison.py
```

---

## Nomenclatura dei percorsi

I tag dei file seguono il pattern:
```
{Tipo}_{Equazione}1d_{ntrain}_Adam_ep{epochs}_visc{nu}_m{modes}_w{width}
```
Esempi:
- `Superv_Burger1d_300_Adam_ep300_visc0.1_m32_w64`
- `Qubit_Heat1d_300_Adam_ep300_visc0.1_m32_w64`
- `CVmode_KS1d_100_Adam_ep300_visc0.1_K257_w64`

Il prefisso `Superv_` indica il FNO classico, `Qubit_` il Q-FNO, `CVmode_` il CV-FNO.

---

## Note teoriche — Motivazione fisica del CV-FNO

### Perché il CV è naturale per processare coefficienti di Fourier

Il layer spettrale del CV-FNO deve applicare una trasformazione lineare ai coefficienti di Fourier `X_k ∈ ℂ` — numeri complessi continui. Il paradigma CV è fisicamente adatto a questo compito per una ragione strutturale precisa.

#### Norma dello stato e displacement: due cose distinte

In entrambi i paradigmi (qubit e CV) la norma dello **stato quantistico** è sempre preservata:

$$\langle \psi | \psi \rangle = 1 \quad \text{sempre}$$

Quello che cambia nei due paradigmi è *dove* risiede l'informazione utile:

| | CV (stati coerenti) | Qubit |
|---|---|---|
| Informazione in | displacement `α ∈ ℂ` | ampiezze di prob. `(α, β)` |
| Norma stato | sempre 1 | sempre 1 |
| Loss channel η | `α → √η α` (stato puro → puro) | stato puro → **stato misto** |
| Misura | `Re(α)` diretto (omodina) | bit `{0,1}`, tomografia per `(α,β)` |

#### Il loss channel CV preserva la purezza dello stato

Per gli stati coerenti — che sono autostati dell'operatore di distruzione `â|α⟩ = α|α⟩` — il bosonic loss channel ha una proprietà eccezionale: manda stati coerenti in stati coerenti.

Il processo fisico è un beam splitter con il vuoto ambientale:

$$|\alpha\rangle|0\rangle_\text{env} \xrightarrow{BS(\eta)} |\sqrt{\eta}\,\alpha\rangle|\sqrt{1-\eta}\,\alpha\rangle_\text{env}$$

Il sistema totale evolve unitariamente. Tracciando fuori l'ambiente, il modo di interesse rimane in uno **stato puro** `|√η α⟩`, con displacement attenuato:

$$\alpha \;\mapsto\; \sqrt{\eta}\,\alpha$$

Questo è un filtro lineare e deterministico sull'ampiezza — esattamente l'operazione necessaria per un layer spettrale tipo FNO.

#### Il loss channel qubit introduce decoerenza

Il canale di amplitude damping qubit (analogo del loss channel) con parametro γ mappa:

$$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle \;\mapsto\; \rho_\text{out} = \begin{pmatrix} |\alpha|^2 + \gamma|\beta|^2 & \sqrt{1-\gamma}\,\alpha\beta^* \\ \sqrt{1-\gamma}\,\alpha^*\beta & (1-\gamma)|\beta|^2 \end{pmatrix}$$

`Tr(ρ_out) = 1` sempre, ma lo stato diventa **misto**: la coerenza off-diagonale decade con `√(1-γ)`. Per estrarre un'ampiezza complessa continua da questo stato sarebbe necessaria la state tomography (esponenzialmente costosa).

#### Conseguenza per il CV-FNO

Il cutoff spettrale (η = 0 per i modi `k ≥ n_fft`) implementato nel circuito CV è fisicamente equivalente a un **filtro passa-basso** sul campo: l'informazione nei modi selezionati viene trasformata senza decoerenza, quella nei modi scartati viene deterministicamente azzerata. Nei qubit lo stesso cutoff deve essere implementato **classicamente** (preprocessing) perché non esiste un gate quantistico che azzeri deterministicamente un'ampiezza senza introdurre mescolamento.

Questo rende il paradigma CV strutturalmente più adatto al processing di informazione analogica continua come i coefficienti di Fourier di un operatore neurale.
