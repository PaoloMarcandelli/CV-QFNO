# orthogonal_exp.py
import torch
import torch.nn as nn

def upper_index(d, device=None):
    # Indici della metà superiore (esclusa diagonale)
    iu, ju = torch.triu_indices(d, d, offset=1, device=device)
    return iu, ju  # (M,), (M,) con M=d(d-1)/2

class Ortho_CV(nn.Module):
    """
    Q = exp(A), A skew-symmetric costruito da M = d(d-1)/2 parametri.
    Applica Q direttamente ai canali della rFFT.
    - in_channels == out_channels == d
    - share_across_freq: un set di parametri per tutte le frequenze (più veloce)
    - Come il FNO classico: solo i primi `modes` modi vengono trasformati,
      i restanti vengono azzerati (filtro passa-basso).
    """
    def __init__(self, in_channels, out_channels, modes,
                 share_across_freq=False, theta_scale=1e-3):
        super().__init__()
        assert in_channels == out_channels, "richiede mappa quadrata"
        self.d = in_channels
        self.m = modes
        self.share = share_across_freq

        M = self.d * (self.d - 1) // 2
        shape = (M,) if share_across_freq else (self.m, M)
        self.thetas = nn.Parameter(theta_scale * torch.randn(*shape))

        iu, ju = upper_index(self.d)
        self.register_buffer("iu", iu, persistent=False)
        self.register_buffer("ju", ju, persistent=False)

    def _build_Q(self, thetas: torch.Tensor, device, dtype):
        """
        Costruisce A skew-sim. e Q=exp(A).
        thetas: (M,) oppure (m,M). Restituisce Q: (m,d,d).
        """
        if thetas.dim() == 1:
            # condivisi: espandi senza copia sulla griglia di frequenze
            thetas = thetas.unsqueeze(0).expand(self.m, -1)

        m, M = thetas.shape
        assert M == self.iu.numel()  # M = d(d-1)/2

        # Alloca A batchato sulle frequenze
        A = torch.zeros(m, self.d, self.d, device=device, dtype=dtype)
        # Riempie metà superiore/inferiore
        A[:, self.iu, self.ju] = thetas
        A[:, self.ju, self.iu] = -thetas

        # Exp di matrice (batchata): (m, d,d)
        Q = torch.linalg.matrix_exp(A)
        return Q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, d, N = x.shape
        assert d == self.d
        X = torch.fft.rfft(x, n=N, dim=-1, norm="ortho")  # (B, d, K) complex
        K = X.size(-1)
        m = min(self.m, K)

        # Solo i primi m modi (come il FNO classico)
        x_low = X[:, :, :m]  # (B, d, m) complex

        # Costruisci Q = exp(A) e applica a parte reale e immaginaria
        Q = self._build_Q(self.thetas, x.device, x.dtype)  # (m, d, d)
        outR = torch.einsum("bik,koi->bok", x_low.real, Q[:m])
        outI = torch.einsum("bik,koi->bok", x_low.imag, Q[:m])

        # Spettro con zeri per i modi alti (filtro passa-basso, come FNO classico)
        out_ft = torch.zeros(B, d, K, dtype=X.dtype, device=x.device)
        out_ft[:, :, :m] = torch.complex(outR, outI)

        return torch.fft.irfft(out_ft, n=N, dim=-1, norm="ortho")


class Ortho_Q(nn.Module):
    """
    Q = exp(A), A skew-symmetric costruito da M = d(d-1)/2 parametri.
    Applica Q direttamente ai canali della rFFT.
    - in_channels == out_channels == d
    - share_across_freq: un set di parametri per tutte le frequenze (più veloce)
    - Come il FNO classico: solo i primi `modes` modi vengono trasformati,
      i restanti vengono azzerati (filtro passa-basso).
    """
    def __init__(self, in_channels, out_channels, modes,
                 share_across_freq=False, theta_scale=1e-3):
        super().__init__()
        assert in_channels == out_channels, "richiede mappa quadrata"
        self.d = in_channels
        self.m = modes
        self.share = share_across_freq

        M = self.d * (self.d - 1) // 2
        shape = (M,) if share_across_freq else (self.m, M)
        self.thetas = nn.Parameter(theta_scale * torch.randn(*shape))

        iu, ju = upper_index(self.d)
        self.register_buffer("iu", iu, persistent=False)
        self.register_buffer("ju", ju, persistent=False)

    def _build_Q(self, thetas: torch.Tensor, device, dtype):
        """
        Costruisce A skew-sim. e Q=exp(A).
        thetas: (M,) oppure (m,M). Restituisce Q: (m,d,d).
        """
        if thetas.dim() == 1:
            # condivisi: espandi senza copia sulla griglia di frequenze
            thetas = thetas.unsqueeze(0).expand(self.m, -1)

        m, M = thetas.shape
        assert M == self.iu.numel()  # M = d(d-1)/2

        # Alloca A batchato sulle frequenze
        A = torch.zeros(m, self.d, self.d, device=device, dtype=dtype)
        # Riempie metà superiore/inferiore
        A[:, self.iu, self.ju] = thetas
        A[:, self.ju, self.iu] = -thetas

        # Exp di matrice (batchata): (m, d,d)
        Q = torch.linalg.matrix_exp(A)
        return Q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, d, N = x.shape
        assert d == self.d
        X = torch.fft.rfft(x, n=N, dim=-1, norm="ortho")  # (B, d, K) complex
        K = X.size(-1)
        m = min(self.m, K)

        # Solo i primi m modi (come il FNO classico)
        x_low = X[:, :, :m]  # (B, d, m) complex

        # Costruisci Q = exp(A) e applica a parte reale e immaginaria
        Q = self._build_Q(self.thetas, x.device, x.dtype)  # (m, d, d)
        outR = torch.einsum("bik,koi->bok", x_low.real, Q[:m])
        outI = torch.einsum("bik,koi->bok", x_low.imag, Q[:m])

        # Modi oltre m lasciati invariati (no azzeramento: i qubit non hanno loss channel)
        out_ft = X.clone()
        out_ft[:, :, :m] = torch.complex(outR, outI)

        return torch.fft.irfft(out_ft, n=N, dim=-1, norm="ortho")


