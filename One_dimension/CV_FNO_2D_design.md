# CV-FNO 2D — Idea di Design del Layer Spettrale

## Motivazione: dal 1D al 2D

Nel caso 1D, il layer `Ortho_CV` applica una matrice ortogonale `Q_k` al vettore dei
canali per ciascuno dei primi `m` modi di Fourier, azzerando i restanti (loss channel
η=0). Questa operazione si decompone naturalmente in `m` circuiti paralleli, uno per
modo.

Il design 2D estende questa logica a un tensore `(B, d, Nx, Ny)` con trasformata
spettrale 2D e aggiunge una dimensione di complessità: la matrice ortogonale deve agire
lungo la dimensione dei **canali** `d`, che nel circuito quantistico vive su registri
separati.

---

## Struttura del circuito 2D

### Step 1 — Encoding (d circuiti paralleli)

Il tensore di input `(B, Nx, Ny, d)` viene diviso in `d` slice lungo la dimensione
canali. Ciascuna slice `X[:, :, :, l]` di forma `(B, Nx, Ny)` viene codificata
**separatamente** in un circuito CV dedicato tramite displacement nella rappresentazione
XX off-diagonale:

```
Circuito l  (l = 0, ..., d-1):
    encoding di  X[:, :, :, l]  →  Nx * Ny qumode
```

### Step 2 — QFT 2D (Cooley-Tukey su ciascun circuito)

Su ciascuno degli `d` circuiti si applica la **QFT 2D** via Cooley-Tukey, decomponibile
in due QFT 1D consecutive sui due registri spaziali:

```
Registro righe  (Nx wire):  QFT_Nx   →  trasforma lungo x
Registro colonne (Ny wire):  QFT_Ny  →  trasforma lungo y
```

Dopo questo step, il wire `(i, j)` del circuito `l` porta il coefficiente spettrale
`X̃[i, j, l]`.

### Step 3 — Layer spettrale ortogonale (kx × ky circuiti paralleli)

Per ciascuna coppia di modi attivi `(i, j)` con `i < kx_max`, `j < ky_max`:

```
Circuito (i, j):

  1. Permutazione dei wire:
     prendi wire (i, j) da ciascuno degli d circuiti di encoding
     → questi d wire portano il vettore  X̃[i, j, :]  ∈ ℂ^d

  2. Brick-wall / piramidale su d wire:
     applica la matrice ortogonale  Q_{i,j} = exp(A_{i,j})
     con A_{i,j}  skew-simmetrica parametrizzata da  M = d(d-1)/2  angoli di Givens
     → Y[i, j, :] = Q_{i,j} · X̃[i, j, :]

  3. Loss channel  η = 0  su tutti gli altri wire dei d circuiti:
     azzera deterministicamente  X̃[i', j', :]  per  (i', j') ≠ (i, j)
```

**Perché il loss channel è necessario**: senza di esso, la brick-wall applicata al
wire `(i, *)` agirebbe sull'intero vettore `X̃[i, j, :]` per **ogni** j, moltiplicando
tutti i vettori lungo ky per la stessa matrice. Il loss channel con η=0 seleziona
esattamente **un** vettore `X̃[i, j, :]` su cui agisce `Q_{i,j}`, lasciando a zero
tutti gli altri. Questo rende i `kx × ky` circuiti paralleli mutuamente indipendenti,
ciascuno responsabile di un solo vettore del tensore spettrale.

### Step 4 — Output

```
Somma dei kx × ky output  →  irfft2  →  tensore (B, Nx, Ny, d)
```

---

## Schema riassuntivo

```
Input (B, Nx, Ny, d)
    │
    ├─ [× d]  Encoding circuito l  →  d × (Nx*Ny qumode)
    │
    ├─ [× d]  QFT 2D (Cooley-Tukey)
    │          →  wire (i,j) del circuito l  ≡  X̃[i,j,l]
    │
    ├─ [× kx×ky]  Per ogni modo attivo (i,j):
    │              permutazione wire  →  brick-wall Q_{i,j} su d wire
    │              loss channel η=0 su tutti gli altri
    │
    └─  irfft2  →  Output (B, Nx, Ny, d)
```

---

## Conteggio parametri del layer spettrale

| Quantità | Valore |
|---|---|
| Modi attivi | `kx × ky` |
| Parametri per modo | `M = d(d-1)/2`  angoli di Givens |
| **Totale** | `kx × ky × d(d-1)/2` |

Confronto con il FNO classico 2D (pesi complessi liberi):
`d × d × kx × ky`  parametri complessi  →  **`2 d² kx ky`** reali.

Il CV-FNO 2D usa un fattore `~4d/(d-1)` parametri in meno.

---

## Connessione con il caso 1D

| | 1D | 2D |
|---|---|---|
| Modi attivi | `k < m` | `(i,j)`,  `i < kx`,  `j < ky` |
| Vettore trasformato | `X̃[k, :]  ∈ ℂ^d` | `X̃[i, j, :]  ∈ ℂ^d` |
| Matrice ortogonale | `Q_k` | `Q_{i,j}` |
| Loss channel | azzera modi `k' ≠ k` | azzera coppie `(i',j') ≠ (i,j)` |
| Circuiti paralleli | `m` | `kx × ky` |
| Parametri totali | `m × d(d-1)/2` | `kx × ky × d(d-1)/2` |
