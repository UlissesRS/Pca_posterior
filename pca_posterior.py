"""PCA de uma posterior: implementacao explicita usando algebra linear do NumPy.

Nao utiliza sklearn.decomposition.PCA nem rotinas prontas de PCA.
O calculo dos autovalores/autovetores usa np.linalg.eigh (diagonalizacao
numerica de matrizes simetricas).

Exemplo:
    from pca_posterior import PCAposterior
    pca = PCAposterior.from_samples(samples)  # shape: (n_amostras, n_parametros)
    u = pca.transform(samples)
    theta = pca.inverse_transform(u)
    theta_aprox, diagnostico = pca.inverse_transform(
        u[..., :2], retornar_erro=True, theta_original=samples
    )

Ou, caso a media e a covariancia sejam conhecidas:
    pca = PCAposterior(media=mu_post, covariancia=cov_post)
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PCAposterior:
    """Decomposicao principal da covariancia de uma posterior.

    Autovetores aparecem nas COLUNAS de ``autovetores``.
    Autovalores estao ordenados do MAIOR para o MENOR.
    """

    media: np.ndarray
    covariancia: np.ndarray

    def __post_init__(self):
        mu = np.asarray(self.media, dtype=float)
        cov = np.asarray(self.covariancia, dtype=float)
        if mu.ndim != 1 or mu.size == 0:
            raise ValueError('media deve ser um vetor 1D nao vazio.')
        n = mu.size
        if cov.shape != (n, n):
            raise ValueError(f'covariancia deve ter formato ({n}, {n}).')
        if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(cov)):
            raise ValueError('media e covariancia devem conter apenas numeros finitos.')
        if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12):
            raise ValueError('covariancia deve ser simetrica.')
        cov = (cov + cov.T) / 2

        # Diagonalizacao de matriz real simetrica: C v_i = lambda_i v_i.
        valores, vetores = np.linalg.eigh(cov)
        ordem = np.argsort(valores)[::-1]
        valores, vetores = valores[ordem], vetores[:, ordem]

        tol = 1e-10 * max(1.0, float(np.max(np.abs(valores))))
        if np.any(valores < -tol):
            raise ValueError('covariancia deve ser semidefinida positiva.')
        valores = np.maximum(valores, 0.0)  # remove negativos espurios de arredondamento
        total = valores.sum()

        self.media = mu.copy()
        self.covariancia = cov.copy()
        self.autovalores = valores
        self.autovetores = vetores
        self.desvios = np.sqrt(valores)
        self.variancia_explicada = valores / total if total > 0 else np.zeros(n)
        self.variancia_acumulada = np.cumsum(self.variancia_explicada)

    @classmethod
    def from_samples(cls, amostras: np.ndarray) -> 'PCAposterior':
        """Estima media e covariancia das amostras apos burn-in (linhas=amostras)."""
        dados = np.asarray(amostras, dtype=float)
        if dados.ndim != 2 or dados.shape[0] < 2 or dados.shape[1] < 1:
            raise ValueError('amostras deve ter formato (N >= 2, n_parametros >= 1).')
        if not np.all(np.isfinite(dados)):
            raise ValueError('As amostras devem ser finitas.')
        mu = dados.mean(axis=0)
        centradas = dados - mu
        cov = centradas.T @ centradas / (dados.shape[0] - 1)
        return cls(mu, cov)

    @property
    def n_parametros(self) -> int:
        return self.media.size

    def _validar_pontos(self, x, nome):
        arr = np.asarray(x, dtype=float)
        if arr.ndim not in (1, 2) or arr.shape[-1] != self.n_parametros:
            raise ValueError(f'{nome} deve ter formato ({self.n_parametros},) ou (N, {self.n_parametros}).')
        return arr

    def transform(self, theta: np.ndarray, n_componentes: int | None = None) -> np.ndarray:
        """u = V.T @ (theta - media); aceita vetor ou linhas de amostras."""
        theta = self._validar_pontos(theta, 'theta')
        k = self._validar_k(n_componentes)
        return (theta - self.media) @ self.autovetores[:, :k]

    def inverse_transform(
        self,
        u: np.ndarray,
        retornar_erro: bool = False,
        theta_original: np.ndarray | None = None,
    ):
        """Reconstrói theta a partir de k componentes (k inferido de u.shape[-1]).

        Por padrão, retorna somente theta_reconstruido (compatibilidade).
        Se retornar_erro=True, retorna (theta_reconstruido, diagnostico).

        O erro teorico e E[||theta - theta_aprox||^2] = sum(lambda[k:]),
        sob a distribuicao cuja covariancia define o PCA.
        Se theta_original for fornecido, tambem calcula o erro observado.
        """
        arr = np.asarray(u, dtype=float)
        if arr.ndim not in (1, 2):
            raise ValueError('u deve ser um vetor ou matriz 2D.')
        k = arr.shape[-1]
        if not 1 <= k <= self.n_parametros:
            raise ValueError('Numero invalido de componentes de u.')
        reconstruido = arr @ self.autovetores[:, :k].T + self.media
        if not retornar_erro:
            return reconstruido

        erro_esperado = float(np.sum(self.autovalores[k:]))
        diagnostico = {
            'n_componentes': k,
            'erro_quadratico_esperado': erro_esperado,
            'erro_quadratico_esperado_por_parametro': erro_esperado / self.n_parametros,
            'variancia_descartada_fracao': (
                erro_esperado / float(np.sum(self.autovalores))
                if np.sum(self.autovalores) > 0 else 0.0
            ),
        }
        if theta_original is not None:
            original = self._validar_pontos(theta_original, 'theta_original')
            if original.shape != reconstruido.shape:
                raise ValueError('theta_original deve ter o mesmo formato da reconstrucao.')
            residuos_quadrados = np.sum((original - reconstruido)**2, axis=-1)
            diagnostico['erro_quadratico_observado'] = float(np.mean(residuos_quadrados))
            diagnostico['mse_por_parametro_observado'] = float(
                np.mean((original - reconstruido)**2)
            )
        return reconstruido, diagnostico

    def _validar_k(self, k):
        if k is None:
            return self.n_parametros
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= self.n_parametros:
            raise ValueError(f'n_componentes deve estar entre 1 e {self.n_parametros}.')
        return int(k)

    def resumo(self) -> str:
        linhas = ['Componente | Autovalor (variancia) | Desvio | Variancia explicada | Acumulada']
        for i, (val, sd, frac, acum) in enumerate(zip(
            self.autovalores, self.desvios, self.variancia_explicada,
            self.variancia_acumulada), 1):
            linhas.append(f'{i:10d} | {val:20.6g} | {sd:6.4g} | {frac:17.2%} | {acum:9.2%}')
        return '\n'.join(linhas)


if __name__ == '__main__':
    # Exemplo autonomo que tambem pode ser executado no terminal.
    # Soma bem restringida e diferenca pouco restringida.
    mu = np.array([0.7, -0.3, 0.8, 0.1])
    v_soma = np.array([1, 1, 0, 0]) / np.sqrt(2)
    v_diferenca = np.array([1, -1, 0, 0]) / np.sqrt(2)
    V = np.column_stack([v_diferenca, np.array([0, 0, 1, 0]),
                         np.array([0, 0, 0, 1]), v_soma])
    C = V @ np.diag([0.25, 0.04, 0.01, 0.0025]) @ V.T
    pca = PCAposterior(media=mu, covariancia=C)
    print(pca.resumo())
    theta = np.array([0.9, -0.4, 0.6, 0.15])
    u = pca.transform(theta)
    print('\nParametros originais:', theta)
    print('Coordenadas do PCA:', u)
    print('Reconstrucao exata:', pca.inverse_transform(u))
    theta_aprox, erros = pca.inverse_transform(
        u[:2], retornar_erro=True, theta_original=theta
    )
    print('Reconstrucao 2D (aproximada):', theta_aprox)
    print('Diagnostico dos erros:', erros)
