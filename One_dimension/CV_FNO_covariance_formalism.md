# CV-FNO — Formalismo della Matrice di Covarianza

Descrizione matematica del layer spettrale CV-FNO in termini di stati gaussiani e
trasformazioni simplettiche sulla matrice di covarianza $\Sigma$.

---

## Notazione e convenzioni

- $n$ modi totali, suddivisi in **registro superiore** ($n/2$ modi, indice $u$)
  e **registro inferiore** ($n/2$ modi, indice $l$).
- Ordinamento delle quadrature: $(x_u,\, x_l,\, p_u,\, p_l)$.
- Matrice di covarianza $\Sigma \in \mathbb{R}^{2n \times 2n}$, scritta in blocchi:

$$\Sigma = \begin{pmatrix} \Sigma_{x_u x_u} & \Sigma_{x_u x_l} & \Sigma_{x_u p_u} & \Sigma_{x_u p_l} \\ \Sigma_{x_l x_u} & \Sigma_{x_l x_l} & \Sigma_{x_l p_u} & \Sigma_{x_l p_l} \\ \Sigma_{p_u x_u} & \Sigma_{p_u x_l} & \Sigma_{p_u p_u} & \Sigma_{p_u p_l} \\ \Sigma_{p_l x_u} & \Sigma_{p_l x_l} & \Sigma_{p_l p_u} & \Sigma_{p_l p_l} \end{pmatrix}$$

- Una trasformazione simplettica $S$ agisce come $\Sigma \to S\,\Sigma\, S^T$.
- Un loss channel con trasmittanza $\tau$ sul modo $j$ agisce come:
  $\Sigma_{j,\cdot} \to \tau\,\Sigma_{j,\cdot}$, $\Sigma_{\cdot,j} \to \tau\,\Sigma_{\cdot,j}$,
  $\Sigma_{jj} \to \tau\,\Sigma_{jj} + \tfrac{1-\tau}{2}\,\mathbb{I}$. Per $\tau=0$:
  azzeramento di tutte le correlazioni con il modo $j$, che torna al vuoto.
- $F$ denota la matrice DFT unitaria di dimensione $n/2$; per la DFT standard,
  $F_{jk} = \tfrac{1}{\sqrt{n/2}}\,e^{2\pi i jk/(n/2)}$, e vale $F^T = F$ (matrice simmetrica),
  $F^{-1} = F^\dagger = F^*$.

---

## Step 0 — Stato di vuoto

$$\boxed{\Sigma^{(0)} = \frac{1}{2}\,\mathbb{I}_{2n \times 2n}}$$

Tutti i blocchi sono $\tfrac{1}{2}\mathbb{I}$; nessuna correlazione tra i modi.

---

## Step 1 — Encoding della matrice dati

La matrice dati $A \in \mathbb{R}^{(n/2)\times(n/2)}$ (simmetrica) viene scritta nel
blocco **off-diagonal** di $\Sigma_{xx}$, che connette registro superiore e inferiore:

$$\boxed{\Sigma^{(1)} = \begin{pmatrix} \tfrac{1}{2}\mathbb{I} & A & 0 & 0 \\ A^T & \tfrac{1}{2}\mathbb{I} & 0 & 0 \\ 0 & 0 & \tfrac{1}{2}\mathbb{I} & 0 \\ 0 & 0 & 0 & \tfrac{1}{2}\mathbb{I} \end{pmatrix}}$$

Fisicamente: $A_{ij}$ è la correlazione $\langle x_i^{(u)}\, x_j^{(l)} \rangle$.
Il blocco $xp$ è ancora zero: lo stato è separabile nelle quadrature posizione–momento.

---

## Step 2 — QFT sul registro inferiore

La QFT applicata agli $n/2$ modi del registro inferiore è una trasformazione simplettica
con matrice:

$$S_{\rm QFT} = \begin{pmatrix} \mathbb{I} & 0 & 0 & 0 \\ 0 & \operatorname{Re}(F) & 0 & -\operatorname{Im}(F) \\ 0 & 0 & \mathbb{I} & 0 \\ 0 & \operatorname{Im}(F) & 0 & \operatorname{Re}(F) \end{pmatrix}$$

che agisce sulle quadrature del registro inferiore come:
$x_l \to \operatorname{Re}(F)\,x_l - \operatorname{Im}(F)\,p_l$,
$p_l \to \operatorname{Im}(F)\,x_l + \operatorname{Re}(F)\,p_l$.

Applicando $\Sigma^{(2)} = S_{\rm QFT}\,\Sigma^{(1)}\,S_{\rm QFT}^T$ e usando l'unitarietà di $F$
($\operatorname{Re}(F)\operatorname{Re}(F)^T + \operatorname{Im}(F)\operatorname{Im}(F)^T = \mathbb{I}$,
$\operatorname{Im}(F)\operatorname{Re}(F)^T = \operatorname{Re}(F)\operatorname{Im}(F)^T$),
i blocchi diagonali rimangono $\tfrac{1}{2}\mathbb{I}$, mentre i blocchi off-diagonal diventano:

$$\boxed{\Sigma^{(2)}_{x_u,\,x_l} = A\,\operatorname{Re}(F)^T, \qquad \Sigma^{(2)}_{x_u,\,p_l} = A\,\operatorname{Im}(F)^T}$$

**Interpretazione:** il blocco $x_u p_l$ è ora non nullo. Unendo i due blocchi si ricostruisce
la DFT completa delle righe di $A$:

$$\Sigma^{(2)}_{x_u,x_l} + i\,\Sigma^{(2)}_{x_u,p_l} = A\underbrace{(\operatorname{Re}(F)^T + i\,\operatorname{Im}(F)^T)}_{=\,F^T\,=\,F} = A\,F$$

La parte reale della trasformata di Fourier per righe di $A$ risiede nel blocco $x_u x_l$;
la parte immaginaria nel blocco $x_u p_l$. Da questo punto in poi **entrambi i blocchi
sono essenziali**.

---

## Step 3 — K circuiti paralleli (learning)

Per replicare il layer spettrale del FNO classico — in cui il $k$-esimo modo di Fourier
viene moltiplicato per una matrice peso $W_k$ indipendente — si usano **K circuiti paralleli**,
ciascuno dei quali opera su una copia indipendente dello stato $\Sigma^{(2)}$.

### Ramo $k$ ($k = 1, \ldots, K$)

#### 3a. Matrice ortogonale $O_k$ sul registro superiore

La trasformazione simplettica corrispondente a $O_k \in O(n/2)$ è:

$$S_{O_k} = \operatorname{diag}(O_k,\, \mathbb{I},\, O_k,\, \mathbb{I})$$

Applicando $\Sigma^{(3,k)} = S_{O_k}\,\Sigma^{(2)}\,S_{O_k}^T$:

$$\Sigma^{(3,k)}_{x_u,\,x_l} = O_k\,A\,\operatorname{Re}(F)^T, \qquad \Sigma^{(3,k)}_{x_u,\,p_l} = O_k\,A\,\operatorname{Im}(F)^T$$

Poiché $O_k$ è reale, agisce **identicamente** sui blocchi $x$ e $p$: la stessa matrice
pre-moltiplica la parte reale e quella immaginaria della trasformata. Ogni colonna della
matrice Fourier-trasformata di $A$ (= ogni modo di Fourier) viene pre-moltiplicata da $O_k$.

#### 3b. Loss channel $\tau=0$ sul registro inferiore (selezione del modo $k$)

Si applicano loss channel con $\tau=0$ su tutti i modi del registro inferiore eccetto il modo $k$
(per cui $\tau=1$). Questo azzera tutte le correlazioni con i modi $j \neq k$:

$$\Sigma^{(4,k)}_{x_u,\,x_l} = O_k\,\bigl[A\,\operatorname{Re}(F)^T\bigr]_{\cdot,\,k}\cdot e_k^T$$

$$\Sigma^{(4,k)}_{x_u,\,p_l} = O_k\,\bigl[A\,\operatorname{Im}(F)^T\bigr]_{\cdot,\,k}\cdot e_k^T$$

dove $[\cdot]_{\cdot,k}$ indica la $k$-esima colonna e $e_k$ il $k$-esimo vettore della base
standard. Il risultato è una matrice di rango 1: **solo il $k$-esimo modo di Fourier sopravvive**,
trasformato da $O_k$.

---

## Step 4 — IQFT sul registro inferiore (per ogni ramo)

La IQFT ha rappresentazione simplettica:

$$S_{\rm IQFT} = \begin{pmatrix} \mathbb{I} & 0 & 0 & 0 \\ 0 & \operatorname{Re}(F)^T & 0 & \operatorname{Im}(F)^T \\ 0 & 0 & \mathbb{I} & 0 \\ 0 & -\operatorname{Im}(F)^T & 0 & \operatorname{Re}(F)^T \end{pmatrix}$$

### Struttura per righe dopo il loss channel

Focalizziamoci su una singola riga $i$ del registro superiore. Dopo il loss channel nel ramo $k$,
il vettore di Fourier corrispondente alla riga $i$ è:

$$\hat{r}_i^{(k)} = \bigl(0,\;\ldots,\;0,\;\underbrace{[O_k\,\hat{A}]_{i,k}}_{k\text{-esima posizione}},\;0,\;\ldots,\;0\bigr)$$

cioè un vettore con **un solo elemento non nullo** in posizione $k$. La IQFT di questo vettore è:

$$r_i^{(k)} = F^{-1}\,\hat{r}_i^{(k)} = [O_k\,\hat{A}]_{i,k}\cdot (F^{-1})_{\cdot,\,k}$$

ovvero la $k$-esima colonna di $F^{-1}$, scalata dal $k$-esimo coefficiente di Fourier trasformato.

### Equivalenza con il FNO classico: dimostrazione tramite linearità della IQFT

Nel FNO classico, si applica **una sola volta** la IDFT al vettore che ha i primi $K$ modi non nulli:

$$r_i^{\rm FNO} = F^{-1}\,\hat{r}_i^{(1,\ldots,K)}, \qquad \hat{r}_i^{(1,\ldots,K)} = \bigl([O_1\hat{A}]_{i,1},\;[O_2\hat{A}]_{i,2},\;\ldots,\;[O_K\hat{A}]_{i,K},\;0,\;\ldots,\;0\bigr)$$

Per la **linearità della IQFT**, questa operazione si decompone esattamente come somma di K trasformate
separate, ognuna su un vettore con un solo elemento non nullo:

$$F^{-1}\,\hat{r}_i^{(1,\ldots,K)} = F^{-1}\!\left[\sum_{k=1}^{K} [O_k\hat{A}]_{i,k}\cdot e_k\right] = \sum_{k=1}^{K} [O_k\hat{A}]_{i,k}\cdot (F^{-1})_{\cdot,k} = \sum_{k=1}^{K} r_i^{(k)}$$

Quindi:

$$\boxed{r_i^{\rm FNO} = \sum_{k=1}^{K} r_i^{(k)}}$$

**K IQFT separate su vettori con un solo elemento non nullo, sommate classicamente, danno
esattamente lo stesso risultato di una singola IQFT sul vettore con i primi K modi non nulli.**
Questo è il nucleo dell'equivalenza tra i K rami paralleli del circuito CV e il layer spettrale
del FNO classico.

---

## Step 5 — Misura omodynica e ricostruzione dell'output

Per ogni ramo $k$, dopo la IQFT si effettua una **misura omodynica delle quadrature $x$**
sul registro superiore. Questo permette di leggere il blocco $\Sigma^{(5,k)}_{x_u,\,x_l}$,
che contiene la parte reale del $k$-esimo contributo in spazio reale.

L'output finale è la **somma classica** dei K rami:

$$\text{output} = \sum_{k=1}^{K} \Sigma^{(5,k)}_{x_u,\,x_l}$$

Sostituendo il risultato dello Step 4 e usando la linearità appena dimostrata:

$$\boxed{\text{output} = \operatorname{Re}\!\left(F^{-1}\!\left[\sum_{k=1}^{K} O_k\,\hat{A}\,\operatorname{diag}(e_k)\right]\right) = \operatorname{Re}\!\left(F^{-1}\,\tilde{A}\right)}$$

dove $\tilde{A}$ è la matrice con solo i primi $K$ modi di Fourier non nulli, ciascuno trasformato
dalla propria matrice $O_k$:

$$\tilde{A}_{\cdot,k} = O_k\,\hat{A}_{\cdot,k} \quad \text{per } k=1,\ldots,K; \qquad \tilde{A}_{\cdot,k} = 0 \quad \text{per } k>K$$

Questa è esattamente la struttura del **layer spettrale del FNO classico**, con $O_k$ ortogonale
al posto di $W_k$ arbitraria.

---

## Confronto con il FNO classico

| | FNO classico | CV-FNO (questo circuito) |
|---|---|---|
| Dominio di Fourier | DFT discreta | QFT → blocchi $\Sigma_{xx}$, $\Sigma_{xp}$ |
| Matrice peso modo $k$ | $W_k \in \mathbb{R}^{d\times d}$ arbitraria | $O_k \in O(d)$ ortogonale |
| Selezione modi $1,\ldots,K$ | troncamento esplicito | loss channel $\tau=0$ su registro inferiore |
| Somma contributi | $\sum_k W_k \hat{u}_k e_k^T$ | somma classica post-misura |
| Ritorno in spazio reale | IDFT | IQFT su registro inferiore |
| Parametri per modo $k$ | $d^2$ reali liberi | $d(d-1)/2$ (generatori di $O_k$) |

Il vincolo di ortogonalità riduce lo spazio dei parametri da $d^2$ a $d(d-1)/2$ per ogni
modo, mantenendo la struttura operativa del layer spettrale.

---

## Schema sinottico del circuito

```
Stato di vuoto  Σ = ½ I
        │
        ▼
  [Encoding]  A → Σ_xu_xl
        │
        ▼
  [QFT registro inferiore]
        │  Σ_xu_xl = A Re(F)ᵀ
        │  Σ_xu_pl = A Im(F)ᵀ
        │
        ├──────────────────────────── ··· ─────────────────────┐
        │  ramo k=1                                ramo k=K    │
        │                                                       │
        ▼                                                       ▼
  [O_1 su reg. sup.]                           [O_K su reg. sup.]
        │                                                       │
        ▼                                                       ▼
  [loss τ=0, j≠1]                              [loss τ=0, j≠K]
  (solo modo 1 vivo)                           (solo modo K vivo)
        │                                                       │
        ▼                                                       ▼
  [IQFT reg. inf.]                             [IQFT reg. inf.]
        │                                                       │
        ▼                                                       ▼
  [Misura omodynica]                           [Misura omodynica]
  Σ_xu_xl (ramo 1)                             Σ_xu_xl (ramo K)
        │                                                       │
        └───────────────────── + ──────────────────────────────┘
                                │
                                ▼
                      output = Σ_k Σ^(5,k)_xu_xl
```

---

## Note finali

- I K rami sono **indipendenti** e possono essere eseguiti in parallelo: la depth del
  circuito non cresce con $K$.
- La misura omodynica su $\Sigma_{x_u x_l}$ legge solo la parte **reale** del contributo
  di Fourier. La parte immaginaria (blocco $\Sigma_{x_u p_l}$) potrebbe essere recuperata
  con una misura omodynica sulle quadrature $p$, se necessario.
- La struttura è completamente **lineare e gaussiana**: nessuna non-linearità è presente
  in questo layer. Le non-linearità del modello globale (ReLU, ecc.) operano tra un layer
  e l'altro nella rete completa.
