from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mlProject import logger
from mlProject.entity.config_entity import ClusteringConfig


class KMeansClustering:
    def __init__(self, cfg: ClusteringConfig):
        self.cfg = cfg
        Path(self.cfg.outputs_dir / 'plots').mkdir(parents=True, exist_ok=True)

    def _choose_k(self, X: np.ndarray, max_k: int) -> int:
        best_k, best_sil = None, -1
        for k in range(2, max_k + 1):
            km = KMeans(n_clusters=k, random_state=self.cfg.kmeans.get('random_state', 42),
                        max_iter=self.cfg.kmeans.get('max_iter', 300),
                        n_init=self.cfg.kmeans.get('n_init', 10))
            labels = km.fit_predict(X)
            sil = silhouette_score(X, labels)
            if sil > best_sil:
                best_sil, best_k = sil, k
        logger.info(f"Auto-selected k={best_k} with silhouette={best_sil:.3f}")
        return best_k or self.cfg.chosen_k

    def _fit_robust(self, X: np.ndarray, n_clusters: int):
        best_inertia = np.inf
        best_model = None
        trials = self.cfg.kmeans.get('robust_trials', 10)
        for i in range(trials):
            km = KMeans(n_clusters=n_clusters, random_state=self.cfg.kmeans.get('random_state', 42) + i,
                        max_iter=self.cfg.kmeans.get('max_iter', 300), n_init=self.cfg.kmeans.get('n_init', 10))
            km.fit(X)
            if km.inertia_ < best_inertia:
                best_inertia = km.inertia_
                best_model = km
        return best_model

    def run(self, non_out_df: pd.DataFrame, outlier_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, KMeans]:
        # Scale selected features
        feats = non_out_df[['Frequency', 'Recency', 'TotalVolume']].copy()
        X = StandardScaler().fit_transform(feats)

        k = self.cfg.chosen_k or self._choose_k(X, self.cfg.kmeans.get('max_k', 12))
        model = self._fit_robust(X, n_clusters=k)
        labels = model.predict(X)
        labeled = non_out_df.copy()
        labeled['Cluster'] = labels

        if outlier_df is not None and len(outlier_df) > 0:
            full = pd.concat([labeled, outlier_df], axis=0)
        else:
            full = labeled

        # Optional mapping to letters
        label_map = self.cfg.label_map
        if label_map:
            mapping = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}  # default
            mapping.update({-1: label_map.get('minus1', 'D'),
                            -2: label_map.get('minus2', 'E'),
                            -3: label_map.get('minus3', 'E'),
                            -4: label_map.get('minus4', 'F')})
            full['ClusterLabel'] = full['Cluster'].map(mapping).fillna('A')

        out_csv = self.cfg.outputs_dir / 'full_clustering.csv'
        full.to_csv(out_csv, index=False)
        logger.info(f"Saved clustering results to {out_csv}")
        return full, model
