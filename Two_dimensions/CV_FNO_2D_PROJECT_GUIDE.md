# CV-FNO 2D: Guida al Progetto Navier-Stokes

Riassunto architetturale e indicazioni per estendere il CV-QFNO da 1D (Burger)
a 2D (Navier-Stokes). Generato dalla conversazione sul progetto Burger1D.

---

## 1. Cosa funziona in 1D (Burger) - Riferimento

### 1.1 Architettura del layer CV 1D

Il layer `OrthoExpSpectralConv1dCV` implementa un circuito Gaussiano completo:

```
x (B, d, N)  dominio spaziale
     |
   x_enc = lambda * x                     # encoding TMS
   Z = rfft(x_enc)                        # (B, d, K),  K = N//2 + 1
     |
   Z' = D_R1 @ O1 @ Z @ O2^T @ D_R2      # interferometri + squeezing
   Z_out = eta(k) * Z'                    # canale lossy (filtro passa-basso)
     |
   y = irfft(Z_out)                       # (B, d, N)
```

### 1.2 Componenti fisiche

| Componente | Shape | Ruolo | Parametrizzazione |
|---|---|---|---|
| lambda | scalare | Encoding TMS: r_ij = 0.5*arcsinh(lambda*D_ij) | exp(log_lam), learnable |
| O1 | (d, d) | Interferometro R1 (canali) | exp(A), A antisimmetrica, d(d-1)/2 param |
| O2 | (K, K) | Interferometro R2 (modi Fourier) | exp(A), A antisimmetrica, K(K-1)/2 param |
| D_R1 | (d,) | Squeezing canali | diag(exp(s)), d param |
| D_R2 | (K,) | Squeezing modi | diag(exp(s)), K param |
| eta(k) | (K,) | Loss channel Gaussiano | exp(-k^2/(2*sigma^2)), sigma learnable |

### 1.3 Equazione fondamentale (eq. 63 del paper)

```
M_out = D_R1 * O_R1 * Re[FFT(M)] * O_R2^T * D_R2 + delta
```

Nel codice:
```python
outR = einsum("oi, bim, jm -> boj", O1, x_low.real, O2_k)
outI = einsum("oi, bim, jm -> boj", O1, x_low.imag, O2_k)
outR = d1[:, None] * outR * d2[None, :]  # squeezing
outR = outR * eta                         # loss channel
```

### 1.4 Encoding nella matrice di covarianza

- Il dato D (matrice 2D: d canali x K frequenze) viene codificato negli elementi
  OFF-DIAGONALI della matrice di covarianza tramite two-mode squeezing (TMS).
- r_ij = 0.5 * arcsinh(lambda * D_ij)
- sigma_ij = lambda * D_ij / 2  (linearmente proporzionale ai dati)
- Heisenberg (sigma + i*Omega/2 >= 0) e' AUTOMATICAMENTE soddisfatto per
  qualsiasi lambda, perche' il TMS e' un'operazione simplettica su vuoto.
- Lambda va regolarizzato per vincolo ENERGETICO (non Heisenberg):
  l'energia di squeezing E = cosh(2r) cresce esponenzialmente.
  Hardware reale: r_max ~ 1.73 (15 dB).

### 1.5 Loss channel come filtro passa-basso

```python
sigma = (n_fft / 4) * exp(log_sigma)
eta(k) = exp(-k^2 / (2*sigma^2))
```

Modella la propagazione in mezzo lossy (fibra ottica):
- Basse frequenze (k ~ 0): eta ~ 1, segnale inalterato
- Alte frequenze (k >> sigma): eta -> 0, segnale attenuato
- sigma e' learnable: la rete impara la bandwidth ottimale

### 1.6 Struttura del modello completo

```
Input (B, N, 2)     [u0(x), x]
  |
fc0: Linear(2, width)
  |  permute -> (B, width, N)
  |
4x [ CVLayer + Conv1d + BatchNorm + ReLU ]    # layer Fourier
  |  permute -> (B, N, width)
  |
fc1: Linear(width, 128) + ReLU
fc2: Linear(128, 1)
  |
Output (B, N)
```

### 1.7 Parametri di riferimento (Burger 1D)

```python
width = 64;  modes = 32;  n_fft = 257  (= 512//2 + 1)
batch_size = 10;  lr = 0.001;  epochs = 300
step_size = 100;  gamma = 0.5
# Parametri modello:
#   FNO classico:  550K
#   Q-FNO qubits:  284K
#   CV-FNO:        167K  (3.3x meno del classico, performance comparabile)
```

---

## 2. Il Problema 2D: Encoding di un Tensore 3D

### 2.1 Il problema fondamentale

In 2D, dopo `nn.Linear(3, width)` e permute, il dato ha forma `(B, d, Nx, Ny)`.
Dopo FFT2: `Z[d, Kx, Ky]` - un tensore 3D.

La matrice di covarianza e' SEMPRE 2D (2n x 2n). Per codificare il tensore 3D
bisogna appiattire le frequenze: Z[d, Kx*Ky]. Questo richiede d + Kx*Ky modi
fisici nel registro R2 -> TROPPI per hardware reale.

Con d=20, mx=my=12: servirebbe d + 144 = 164 modi con un interferometro O2
di dimensione 144x144 (~10K parametri, matrix_exp costosa).

### 2.2 Approcci considerati e scartati

**Fock encoding con 3 registri (d + mx + my modi)**:
- Codifica Z nelle ampiezze della base di Fock a Hamming weight 3
- Elegante in teoria, ma sf.ops.Ket e' SOLO simulazione
- Preparare uno stato Fock entangled arbitrario richiede gate non-Gaussiani
  (KLM protocol, interazioni non-lineari) -> non fattibile su hardware

**Encoding CV con flatten completo**:
- d + mx*my modi -> troppi per hardware
- Interferometro O2 troppo grande

---

## 3. Soluzione Scelta: Split-Step CV-FNO 2D

### 3.1 Idea chiave

Riutilizzare il CIRCUITO 1D identico a Burger, applicandolo in modo alternato
lungo le due dimensioni spaziali. Analogo allo split-step Fourier method
usato in ottica per la propagazione in fibra.

### 3.2 Architettura del layer CV 2D (OrthoExpSpectralConv2dCV)

```
Input x (B, d, Nx, Ny)    dominio spaziale
         |
      FFT2 + troncamento
         v
Z (B, d, mx, my)          dominio di Fourier, modi rilevanti
         |
    +--------------------------+
    | PASS 1: lungo kx         |
    | Per ogni ky = 0..my-1:   |
    |   slice = Z[:,:,:,ky]    |  <- matrice (B, d, mx) = caso 1D!
    |   -> lambda encoding     |
    |   -> O1 (d,d) canali     |
    |   -> O2x (mx,mx) modi    |  Circuito CV 1D
    |   -> D_R1, D_R2x         |  con d + mx modi
    |   -> eta_x(kx)           |
    +--------------------------+
         |
      transpose: (d, mx, my) -> (d, my, mx)
         |
    +--------------------------+
    | PASS 2: lungo ky         |
    | Per ogni kx = 0..mx-1:   |
    |   slice = Z'[:,:,:,kx]   |  <- matrice (B, d, my) = caso 1D!
    |   -> lambda encoding     |
    |   -> O1' (d,d) canali    |
    |   -> O2y (my,my) modi    |  Circuito CV 1D
    |   -> D_R1', D_R2y        |  con d + my modi
    |   -> eta_y(ky)           |
    +--------------------------+
         |
      transpose back + zero-pad + iFFT2
         v
Output y (B, d, Nx, Ny)   dominio spaziale
```

### 3.3 Due varianti

**A) Pesi condivisi (isotropo)** - consigliato per problemi periodici:
- O2x = O2y = O2 (stesso interferometro per entrambe le direzioni)
- Stessi D_R2, eta, lambda per i due pass
- Meno parametri, motivato fisicamente: PDE isotrope e periodiche
  hanno le stesse correlazioni in kx e ky

**B) Pesi separati (anisotropo)**:
- O2x != O2y, parametri diversi per i due pass
- Piu' flessibile, necessario per problemi con anisotropia

### 3.4 Vantaggi

| Proprieta' | Valore |
|---|---|
| Modi fisici per esecuzione | d + max(mx, my) |
| Esecuzioni quantistiche | mx + my (sequenziali) |
| Circuito quantistico | IDENTICO al caso 1D |
| Parametri interferometri | d(d-1)/2 + mx(mx-1)/2 + my(my-1)/2 |
| Analogia fisica | Split-step Fourier method (ottica) |
| Hardware | Realizzabile con circuito 1D ripetuto |

### 3.5 Implementazione PyTorch (pseudocodice)

```python
class OrthoExpSpectralConv2dCV(nn.Module):
    def __init__(self, in_channels, out_channels, mx, my,
                 shared_weights=True, theta_scale=1e-3):
        super().__init__()
        self.d = in_channels
        self.mx = mx
        self.my = my

        # Encoding
        self.log_lam = nn.Parameter(torch.tensor(0.0))

        # O1: interferometro canali (d, d)
        M1 = d * (d - 1) // 2
        self.thetas1 = nn.Parameter(theta_scale * torch.randn(M1))

        # O2x: interferometro modi kx (mx, mx)
        M2x = mx * (mx - 1) // 2
        self.thetas2x = nn.Parameter(theta_scale * torch.randn(M2x))

        if shared_weights:
            # O2y = O2x (pesi condivisi, richiede mx == my)
            self.thetas2y = self.thetas2x  # alias
        else:
            M2y = my * (my - 1) // 2
            self.thetas2y = nn.Parameter(theta_scale * torch.randn(M2y))

        # Squeezing
        self.squeeze_R1 = nn.Parameter(torch.zeros(d))
        self.squeeze_R2x = nn.Parameter(torch.zeros(mx))
        self.squeeze_R2y = ...  # condiviso o separato

        # Loss channel
        self.log_sigma_x = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_y = ...  # condiviso o separato
        self.register_buffer("freq_x", torch.arange(mx, dtype=torch.float))
        self.register_buffer("freq_y", torch.arange(my, dtype=torch.float))

    def forward(self, x):
        B, d, Nx, Ny = x.shape
        lam = torch.exp(self.log_lam)

        # FFT2
        Z = torch.fft.rfft2(lam * x, dim=(-2, -1), norm="ortho")
        # Z: (B, d, Nx, Ny//2+1)
        Kx, Ky = Z.shape[-2], Z.shape[-1]
        kx = min(self.mx, Kx)
        ky = min(self.my, Ky)
        Z_low = Z[:, :, :kx, :ky]  # (B, d, kx, ky)

        O1 = self._build_O(...)   # (d, d)
        O2x = self._build_O(...)  # (mx, mx)
        O2y = self._build_O(...)  # (my, my)

        # PASS 1: applica O1 e O2x per ogni ky
        # (B, d, kx, ky) -> einsum su assi (d, kx) per ogni ky
        outR = einsum("oi, bimj, pm -> bopj", O1, Z_low.real, O2x[:kx,:kx])
        outI = einsum("oi, bimj, pm -> bopj", O1, Z_low.imag, O2x[:kx,:kx])
        # Squeezing e loss channel lungo kx
        outR = d1[:,None,None] * outR * d2x[None,:,None]
        outR = outR * eta_x[None,:,None]  # (kx,) broadcast

        # PASS 2: transpose kx<->ky, applica O1' e O2y
        outR = outR.permute(0, 1, 3, 2)  # (B, d, ky, kx)
        outR = einsum("oi, bimj, pm -> bopj", O1, outR, O2y[:ky,:ky])
        # Squeezing e loss channel lungo ky
        outR = outR * d2y[None,:,None] * eta_y[None,:,None]
        outR = outR.permute(0, 1, 3, 2)  # back to (B, d, kx, ky)

        # Zero-pad + iFFT2
        out_ft = torch.zeros(B, d, Kx, Ky, dtype=Z.dtype, device=x.device)
        out_ft[:, :, :kx, :ky] = torch.complex(outR, outI)
        return torch.fft.irfft2(out_ft, s=(Nx, Ny), dim=(-2,-1), norm="ortho")
```

NOTA: lo pseudocodice sopra e' una traccia. L'implementazione reale deve
gestire correttamente parte reale/immaginaria in entrambi i pass, e il secondo
pass deve riapplicare O1 sul risultato del primo (non sull'input originale).

---

## 4. Struttura del Modello 2D Completo

### 4.1 FNO 2D classico (riferimento)

```
Input (B, Nx, Ny, 3)    [vx(x,y), vy(x,y), grid_x, grid_y] o simile
  |
fc0: Linear(3, width)    # o Linear(T_in + 2, width) per time-stepping
  |  permute -> (B, width, Nx, Ny)
  |
4x [ SpectralConv2d + Conv2d(1x1) + BatchNorm2d + ReLU ]
  |  permute -> (B, Nx, Ny, width)
  |
fc1: Linear(width, 128) + ReLU
fc2: Linear(128, 1)      # o Linear(128, T_out) per multi-step
  |
Output (B, Nx, Ny)
```

### 4.2 CV-FNO 2D (da implementare)

Stessa struttura, ma SpectralConv2d -> OrthoExpSpectralConv2dCV.
Il residual path (Conv2d 1x1) resta classico (come in 1D).

```
4x [ CVLayer2d(width, width, mx, my) + Conv2d(width, width, 1) + BN2d + ReLU ]
```

---

## 5. Dati Navier-Stokes

### 5.1 Dataset standard (Li et al. 2021)

- File: `NavierStokes_V1e-3_N5000_T50.mat` o `NavierStokes_V1e-4_N10000_T30.mat`
- Formato: vorticity omega(x, y, t) su griglia 64x64, periodicita' su [0, 2*pi]^2
- Task: dato omega(x, y, 0:T_in), predire omega(x, y, T_in:T_in+T_out)
  Tipicamente T_in = 10, T_out = 1 (autoregressive) o T_out = 40
- Input: (B, Nx, Ny, T_in) -> Linear -> (B, Nx, Ny, width) -> ...

### 5.2 Parametri tipici per FNO 2D su Navier-Stokes

```python
modes = 12           # sia kx che ky
width = 20           # piu' piccolo che in 1D
batch_size = 20
learning_rate = 1e-3
epochs = 500
step_size = 100
gamma = 0.5
```

Per CV-FNO 2D:
```python
mx = my = 12         # modi troncati (come FNO classico)
width = 20
shared_weights = True  # problema isotropo periodico
```

---

## 6. Vincolo Energetico TMS (da implementare)

Anche in 2D, lambda va regolarizzato per plausibilita' fisica:

```python
# Parametro di squeezing medio
# r = 0.5 * arcsinh(lambda * |Z|)
# Penalita': hinge loss su r > r_max (15 dB ~ r_max = 1.73)

def tms_penalty(self, Z_low, r_max=1.73):
    lam = torch.exp(self.log_lam)
    r = 0.5 * torch.arcsinh(lam * Z_low.abs())
    return torch.mean(F.relu(r - r_max) ** 2)

# Nel training loop:
# loss = l2_loss + alpha_tms * model.tms_penalty()
```

---

## 7. Narrativa per il Paper

Struttura consigliata:

1. **Introduzione**: FNO + quantum computing, motivazione CV
2. **Teoria CV-FNO**: encoding in covarianza, interferometri, squeezing, loss channel
3. **1D (Burger)**: risultato completo, confronto FNO/Q-FNO/CV-FNO
   - Performance comparabile con 3.3x meno parametri
4. **Estensione 2D**: split-step CV-FNO
   - Motivazione: impossibilita' di encoding 3D diretto in covarianza
   - Soluzione: alternating direction con circuito 1D ripetuto
   - Analogia con split-step Fourier method (ottica)
   - Due varianti: near-term (ibrido) e future hardware (griglia piena)
5. **2D (Navier-Stokes)**: risultato su NS, confronto con FNO classico
6. **Discussione hardware**: requisiti fisici, scalabilita'

Punto di forza: il CV-FNO usa MENO parametri del classico perche'
gli interferometri ortogonali hanno O(d^2) parametri vs O(d^2 * modes)
del FNO classico, e il loss channel fornisce regolarizzazione naturale.

---

## 8. File di Riferimento dal Progetto 1D

Il progetto Burger1D e' in: `/home/paolo/Quantum_CV_FNO/Burger1D/`

| File | Contenuto |
|---|---|
| `orthogonal.py` | OrthoExpSpectralConv1dFast (qubits), OrthoExpSpectralConv1dCV (CV) |
| `models.py` | Net1d, QNet1d, CVNet1d + SimpleBlock per ciascuno |
| `get_parameters.py` | Configurazione centralizzata |
| `FNO_classical.py` | Training FNO classico |
| `FNO_qubits.py` | Training Q-FNO |
| `FNO_qumodes.py` | Training CV-FNO |
| `utilities3.py` | MatReader, LpLoss, UnitGaussianNormalizer |
| `plot_comparison.py` | Plot confronto 3 modelli (loss, resolution, parametri) |

---

## 9. Checklist Implementazione 2D

- [ ] Creare `orthogonal_2d.py` con `OrthoExpSpectralConv2dCV` (split-step)
- [ ] Creare `models_2d.py` con `CVNet2d`, `Net2d`, `QNet2d`
- [ ] Creare `get_parameters.py` con config NS (modes, width, data path, ecc.)
- [ ] Adattare `utilities3.py` per dati 2D (o importare da Burger1D)
- [ ] Script training: `FNO_classical_2d.py`, `FNO_qumodes_2d.py`
- [ ] Script plot confronto
- [ ] Implementare vincolo energetico TMS nel training loop
- [ ] Test super-resolution 2D (valutare a risoluzioni > training)
