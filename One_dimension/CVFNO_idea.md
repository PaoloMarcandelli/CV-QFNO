# CV-FNO — Idea generale

## Cos'è il CV-FNO

Il **CV-FNO** (Continuous-Variable Fourier Neural Operator) è una variante del
Fourier Neural Operator classico in cui il layer spettrale — il cuore computazionale
del modello — è ispirato ai **circuiti quantistici a variabili continue** (CV quantum
computing).

L'obiettivo è risolvere equazioni differenziali alle derivate parziali (PDE) in modo
supervisionato, mappando condizioni iniziali a soluzioni: `u_0 ↦ u(·, T)`.

---

## Perché il paradigma CV è naturale per le PDE

### Il layer spettrale opera su numeri complessi continui

Il FNO classico applica una trasformazione lineare ai **coefficienti di Fourier** del
campo:

```
X = rfft(u)     →     Y = W · X     →     y = irfft(Y)
```

I coefficienti `X_k ∈ ℂ` sono numeri complessi continui — non bit, non probabilità.
La trasformazione `W` è una matrice di numeri complessi liberi.

Il paradigma CV è fisicamente adatto a questo compito perché la sua unità di
informazione è precisamente un numero complesso continuo: il **displacement** `α ∈ ℂ`
di uno stato coerente `|α⟩`, autostato dell'operatore di distruzione con `â|α⟩ = α|α⟩`.

### Il loss channel CV preserva la purezza — quello qubit no

Entrambi i paradigmi (qubit e CV) conservano sempre la norma dello stato quantistico.
Ciò che differisce è dove risiede l'informazione utile e come si comporta sotto
l'azione di un canale di perdita:

| | CV (stati coerenti) | Qubit |
|---|---|---|
| Informazione in | displacement `α ∈ ℂ` | ampiezze `(α, β)` |
| Loss channel η | `α → √η · α` (stato puro → puro) | stato puro → **stato misto** |
| Misura diretta | `Re(α)` via omodina | bit `{0,1}`, tomografia per ricostruire `(α,β)` |

Il **bosonic loss channel** per stati coerenti agisce come un beam splitter con il
vuoto ambientale:

```
|α⟩ |0⟩_env  →  |√η α⟩ |√(1-η) α⟩_env
```

Tracciando fuori l'ambiente, il modo rimane in uno stato puro `|√η α⟩`: il displacement
si attenua di `√η`, ma non c'è decoerenza. Questo è un **filtro lineare deterministico**
sull'ampiezza — esattamente l'operazione di un layer spettrale con cutoff.

Per i qubit, il canale di amplitude damping analogo porta lo stato puro a uno **stato
misto**: la coerenza off-diagonale decade, l'informazione si disperde nell'ambiente, e
recuperare un'ampiezza complessa continua richiederebbe una tomografia esponenzialmente
costosa.

---

## Struttura del circuito CV nel layer spettrale

Il layer `OrthoExpSpectralConv1dCV` (implementazione 1D) opera in quattro passi:

### 1. Encoding con squeezing (TMS)

```
X = rfft(λ · u)      con λ = exp(log_λ)   (scaling apprendibile)
```

Il parametro `λ` è un **two-mode squeezing** effettivo: scala l'ampiezza prima
dell'ingresso nel circuito, controllando il range dinamico dei displacement.

### 2. Circuito Gaussiano (interferometri + squeezing)

Il cuore del layer è la trasformazione:

```
Z = D_{R1} · O1 · X · O2ᵀ · D_{R2}
```

dove:

| Operatore | Dimensione | Ruolo fisico | Implementazione |
|---|---|---|---|
| `O1` | `(d, d)` | Interferometro sui canali | `exp(A1)`, A1 skew-simmetrica |
| `O2` | `(K, K)` | Interferometro sui modi | `exp(A2)`, A2 skew-simmetrica |
| `D_{R1}` | `diag(d)` | Squeezing sui canali | `diag(exp(r1))` |
| `D_{R2}` | `diag(K)` | Squeezing sui modi | `diag(exp(r2))` |

Gli interferometri `O1`, `O2` sono matrici **ortogonali** costruite come esponenziale
di una matrice antisimmetrica (decomposizione in rotazioni di Givens). Ogni rotazione
di Givens corrisponde fisicamente a un **beam splitter** a due modi.

Lo squeezing `D_R` è un'operazione Gaussiana a singolo modo che comprime o espande
la distribuzione di un'ampiezza.

### 3. Loss channel (filtro passa-basso)

```
η(k) = exp(-k² / (2σ²))      σ = (K/4) · exp(log_σ)
```

Il loss channel attenua i modi ad alta frequenza:
- `η(k) ≈ 1` per `k` piccoli  →  modi a bassa frequenza passano quasi invariati
- `η(k) ≈ 0` per `k > K`    →  taglio netto dei modi non attivi

Il parametro `σ` è apprendibile e determina la larghezza del filtro. Fisicamente:
ogni modo è accoppiato a un ambiente tramite un beam splitter con trasmissività `η(k)`.
Il displacement risultante è `√η(k) · Z_k` — attenuazione deterministica, senza
decoerenza.

### 4. Output

```
y = irfft(η · Z)      →      tensore (B, N, d)
```

---

## Schema del layer completo

```
Input  u  (B, N, d)
    │
    ▼
rfft + scaling λ  →  X  (B, K, d)      K = N//2 + 1
    │
    ▼
O2ᵀ sui modi  →  X'  (B, K, d)         interferometro R2
    │
    ▼
D_{R2} sulle righe  →  X''  (B, K, d)  squeezing modi
    │
    ▼
O1 sui canali  →  X'''  (B, K, d)       interferometro R1
    │
    ▼
D_{R1} sulle colonne  →  Z  (B, K, d)  squeezing canali
    │
    ▼
η(k) · Z  →  Z'  (B, K, d)             loss channel
    │
    ▼
irfft  →  Output  (B, N, d)
```

---

## Conteggio parametri

| Componente | Parametri |
|---|---|
| Scaling `log_λ` | 1 |
| Interferometro O1 (canali) | `d(d-1)/2` |
| Interferometro O2 (modi) | `K(K-1)/2` |
| Squeezing canali `r1` | `d` |
| Squeezing modi `r2` | `K` |
| Larghezza filtro `log_σ` | 1 |
| **Totale per layer** | `d(d-1)/2 + K(K-1)/2 + d + K + 2` |

Confronto con il FNO classico (pesi complessi liberi `d × d × K` complessi):
il CV-FNO usa parametri proporzionali a `d² + K²` invece di `d² × K` — una riduzione
significativa quando `K` è grande.

---

## Posizione nell'architettura globale

Il CV-FNO usa la stessa architettura backbone del FNO classico (`SimpleBlock1d`),
sostituendo solo il layer spettrale:

```
Input (B, N, 2)  [funzione + griglia]
    │
fc0: Linear(2 → width)     lifting ai canali interni
    │
[× 4 layer FNO]:
    ├─ OrthoExpSpectralConv1dCV(x)    ← layer spettrale CV
    └─ Conv1d(width, width, 1)(x)     ← bypass locale
    →  BatchNorm + ReLU
    │
fc1: Linear(width → 128) + ReLU
fc2: Linear(128 → 1)
    │
Output (B, N)
```

Il bypass locale (`Conv1d` kernel=1) cattura le interazioni spaziali locali, mentre
il layer CV cattura le interazioni globali tramite lo spazio di Fourier.

---

## Sintesi dell'idea

Il CV-FNO sostituisce i pesi complessi liberi del FNO classico con un **circuito
Gaussiano parametrizzato**: due interferometri (rotazioni ortogonali) e due set di
squeezing agiscono sul tensore dei coefficienti di Fourier, seguiti da un loss channel
che implementa il filtro passa-basso. L'intera trasformazione è lineare, differenziabile
e parametrizzata da un numero di parametri che cresce come `d² + K²` invece di `d²K`.

La scelta del paradigma CV rispetto ai qubit è motivata strutturalmente: i coefficienti
di Fourier sono displacement di stati coerenti, il loss channel attenua i modi senza
introdurre decoerenza, e la misura (homodyne) estrae direttamente le ampiezze complesse
senza tomografia.
