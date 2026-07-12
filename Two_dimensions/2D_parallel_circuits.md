# CV-FNO 2D — Circuiti paralleli per tensori 3D

## Il problema: come applicare un gate quantistico a un tensore

Nel caso 1D il layer spettrale riceve un tensore `(B, d, K)`, dove `d` è il numero di
canali e `K` il numero di modi di Fourier attivi. Per ogni modo `k` si applica
indipendentemente una matrice ortogonale `Q_k ∈ ℝ^{d×d}` al vettore dei canali:

```
Y[:, :, k] = Q_k · X[:, :, k]      k = 0, ..., K-1
```

Questo corrisponde a `K` circuiti CV paralleli, uno per modo, ciascuno con `d` qumode.

Nel caso 2D il tensore spettrale è `(B, d, Kx, Ky)`: per ogni coppia di modi `(i, j)`
si deve applicare `Q_{i,j} ∈ ℝ^{d×d}` al vettore dei canali `X[:, :, i, j] ∈ ℂ^d`.
Il tensore 3D spaziale `(d, Kx, Ky)` introduce la difficoltà principale: **un circuito
quantistico è un oggetto fisicamente 1D (lista di wire)**. Bisogna stabilire come
assegnare i wire fisici alle tre dimensioni logiche del tensore.

---

## La soluzione: d circuiti di encoding + Kx×Ky circuiti spettrali

### Fase 1 — d circuiti di encoding (uno per canale)

Il tensore `(B, Nx, Ny, d)` viene suddiviso in `d` slice lungo la dimensione canali.
Ogni slice `X[:, :, :, l]` di forma `(B, Nx, Ny)` viene codificata in un circuito
CV dedicato tramite displacement:

```
Circuito l  (l = 0, ..., d-1):
    Nx × Ny qumode
    wire (i, j)  ←  displacement  X[b, i, j, l]
```

Ci sono quindi `d` circuiti, ognuno con `Nx × Ny` qumode, ognuno responsabile di
un solo canale. Geometricamente: ogni circuito è una "fetta" del cubo `(d, Nx, Ny)`
lungo la dimensione dei canali.

### Fase 2 — QFT 2D su ciascun circuito

Su ciascuno degli `d` circuiti si applica la QFT 2D, realizzabile come due QFT 1D
consecutive (Cooley-Tukey):

```
Registro righe  (Nx wire):  QFT_{Nx}  →  trasforma lungo x
Registro colonne (Ny wire):  QFT_{Ny}  →  trasforma lungo y
```

Dopo questa fase, il wire `(i, j)` del circuito `l` porta il coefficiente spettrale
`X̃[b, i, j, l]`. Il significato fisico è invariato: il displacement del wire misura
l'ampiezza del modo `(i, j)` nel canale `l`.

### Fase 3 — Kx×Ky circuiti spettrali (uno per coppia di modi attivi)

Questo è il cuore del layer. Per ogni coppia `(i, j)` con `i < Kx`, `j < Ky` si
costruisce un circuito dedicato su `d` wire, raccogliendo il wire `(i, j)` da
ciascuno degli `d` circuiti di encoding:

```
Circuito (i, j)  con  d wire:

    wire 0  ←  wire (i, j) del circuito di encoding l=0   →  X̃[b, i, j, 0]
    wire 1  ←  wire (i, j) del circuito di encoding l=1   →  X̃[b, i, j, 1]
    ...
    wire d-1 ←  wire (i, j) del circuito di encoding l=d-1 → X̃[b, i, j, d-1]
```

Su questi `d` wire si applica la matrice ortogonale `Q_{i,j} = exp(A_{i,j})`, con
`A_{i,j}` skew-simmetrica parametrizzata da `M = d(d-1)/2` angoli di Givens
(brick-wall di beam splitter a due modi):

```
Y[b, i, j, :] = Q_{i,j} · X̃[b, i, j, :]
```

#### Perché il loss channel è indispensabile

Senza loss channel, la brick-wall applicata al wire `(i, j)` del circuito di encoding
`l` agirebbe **in parallelo** su tutti i wire con la stessa coordinata `i` o `j`, perché
i qumode dello stesso circuito sono fisicamente connessi. Il risultato sarebbe che ogni
`Q_{i,j}` moltiplica non solo il vettore `X̃[b, i, j, :]` ma anche tutti i vettori
`X̃[b, i', j', :]` per `(i', j') ≠ (i, j)`.

Il **loss channel con η = 0** risolve il problema azzerando deterministicamente il
displacement di tutti i wire `(i', j')` non selezionati **prima** che la brick-wall
agisca:

```
Per ogni circuito di encoding l:
    wire (i', j') con (i', j') ≠ (i, j)  →  loss channel η=0  →  displacement = 0
    wire (i, j)                           →  nessun loss        →  displacement = X̃[b, i, j, l]
```

Questo rende i `Kx × Ky` circuiti spettrali **mutuamente indipendenti**: ciascuno
riceve esattamente il vettore di canali corrispondente alla propria coppia di modi, e
nessun altro.

### Fase 4 — Output

I `Kx × Ky` output vengono sommati e ricostruiti nel dominio spaziale:

```
irfft2  →  tensore (B, Nx, Ny, d)
```

---

## Schema visivo

```
Input  (B, Nx, Ny, d)
    │
    ├─ [× d]  Encoding circuito l  →  d circuiti, ognuno con Nx×Ny qumode
    │          wire (i, j)  ←  X[b, i, j, l]
    │
    ├─ [× d]  QFT 2D (Cooley-Tukey)
    │          wire (i, j) del circuito l  ≡  X̃[b, i, j, l]
    │
    ├─ [× Kx×Ky]  Per ogni modo attivo (i, j):
    │              ┌─ loss η=0 su tutti i wire (i',j') ≠ (i,j) in ogni circuito l
    │              └─ brick-wall Q_{i,j} sui d wire estratti dal modo (i,j)
    │                 → Y[b, i, j, :] = Q_{i,j} · X̃[b, i, j, :]
    │
    └─  irfft2  →  Output  (B, Nx, Ny, d)
```

---

## Conteggio parametri

| Quantità | Formula |
|---|---|
| Modi attivi | `Kx × Ky` |
| Parametri per modo (angoli di Givens) | `M = d(d-1)/2` |
| **Totale CV-FNO 2D** | `Kx × Ky × d(d-1)/2` |
| Totale FNO classico 2D (pesi complessi) | `2 × d² × Kx × Ky` |
| Rapporto di riduzione | `~4d/(d-1)` |

Per `d = 64`: il CV-FNO 2D usa circa **130 volte meno parametri** nel layer spettrale.

---

## Confronto 1D vs 2D

| | 1D | 2D |
|---|---|---|
| Tensore spettrale | `(d, K)` | `(d, Kx, Ky)` |
| Modi attivi | `k < K` | `(i,j)`,  `i < Kx`,  `j < Ky` |
| Vettore trasformato | `X̃[k, :] ∈ ℂ^d` | `X̃[i, j, :] ∈ ℂ^d` |
| Matrice ortogonale | `Q_k` (una per modo) | `Q_{i,j}` (una per coppia) |
| Circuiti di encoding | `1` (tutti i canali insieme) | `d` (uno per canale) |
| Circuiti spettrali paralleli | `K` | `Kx × Ky` |
| Necessità del loss channel | sì (azzera modi `k' ≠ k`) | sì (azzera coppie `(i',j') ≠ (i,j)`) |
| Parametri totali | `K × d(d-1)/2` | `Kx × Ky × d(d-1)/2` |
