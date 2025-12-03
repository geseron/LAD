import numpy as np
from useful import pattern_covers  # ← явный импорт

class MPPPatternGenerator:
    def __init__(self):
        pass

    def fit(self, X, y):
        Omega_plus = X[y == 1]
        Omega_minus = X[y == 0]
        if len(Omega_plus) == 0:
            return []
        patterns = []
        for beta in Omega_plus:
            mask, compressed_vals = self._enlarge_to_mpp(beta, Omega_plus, Omega_minus)
            if mask.sum() > 0:
                patterns.append((mask, compressed_vals))
        return self._deduplicate(patterns)

    def _enlarge_to_mpp(self, beta, Omega_plus, Omega_minus):
        mask = np.ones(len(beta), dtype=bool)
        n = len(beta)
        improved = True
        while improved:
            improved = False
            best_k = None
            min_ratio = float('inf')

            for k in range(n):
                if not mask[k]:
                    continue
                new_mask = mask.copy()
                new_mask[k] = False
                if new_mask.sum() == 0:
                    continue
                compressed_vals = beta[new_mask]
                
                if self._is_positive_pattern(new_mask, compressed_vals, Omega_plus, Omega_minus):
                    # Вычисляем d⁺ и d⁻
                    d_plus, d_minus = self.count_coverage(new_mask, compressed_vals, Omega_plus, Omega_minus)
                    # Если d_minus = 0, отношение бесконечно — избегаем деления на ноль
                    ratio = d_plus / (d_minus + 1e-9)  # добавляем малое число, чтобы избежать деления на 0
                    
                    if ratio < min_ratio:
                        min_ratio = ratio
                        best_k = k

            if best_k is not None:
                mask[best_k] = False
                improved = True

        return mask, beta[mask]

    def _is_positive_pattern(self, mask, compressed_vals, Omega_plus, Omega_minus):
        # Должен покрывать хотя бы один из Omega_plus
        covers_plus = False
        for x in Omega_plus:
            if pattern_covers(mask, compressed_vals, x):
                covers_plus = True
                break
        if not covers_plus:
            return False

        # Должен НЕ покрывать ни одного из Omega_minus
        for x in Omega_minus:
            if pattern_covers(mask, compressed_vals, x):
                return False  # Найден нарушитель!
        return True

    def _deduplicate(self, patterns):
        unique = []
        for mask, vals in patterns:
            is_dup = False
            for m, v in unique:
                if np.array_equal(mask, m) and np.array_equal(vals, v):
                    is_dup = True
                    break
            if not is_dup:
                unique.append((mask, vals))
        return unique
    
    def count_coverage(self, mask, vals, Omega_plus, Omega_minus):
        """Возвращает (d_plus, d_minus) — число покрытий."""
        d_plus = sum(pattern_covers(mask, vals, x) for x in Omega_plus)
        d_minus = sum(pattern_covers(mask, vals, x) for x in Omega_minus)
        return d_plus, d_minus