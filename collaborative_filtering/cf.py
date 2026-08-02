import pandas as pd
from surprise import Dataset, Reader, KNNBasic
from surprise.model_selection import cross_validate
import pickle
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CollaborativeFiltering:

    
    def __init__(self):
        self.df = pd.DataFrame()
        self.model = None
        self.trainset = None
        self.all_places = []
        logger.info("CollaborativeFiltering instance initialized.")

    # random_state: gunakan int; None artinya tidak mengatur seed. (Hindari syntax PEP604 agar kompatibel Python<3.10)
    def evaluate_model(self, k=30, cv=5, random_state=42, use_manual=False):
        """
        Evaluasi KNN collaborative filtering dengan cross-validation.
        Mengembalikan dict berisi 'test_rmse', 'test_mae', 'fit_time', 'test_time'
        (sesuai output surprise.cross_validate), sehingga bisa diakses seperti:
        results['test_rmse'][i], results['test_mae'][i], dst.
        """
        if self.df is None or self.df.empty:
            logger.error("DataFrame kosong. Set self.df terlebih dahulu sebelum evaluasi.")
            return None

        # Pastikan kolom yang diperlukan ada
        required_cols = {'user_id', 'boarding_house_id', 'rating'}
        if not required_cols.issubset(self.df.columns):
            missing = required_cols - set(self.df.columns)
            logger.error(f"Kolom hilang untuk evaluasi: {missing}")
            return None

        # Bersihkan data minimal (hapus baris NaN & pastikan tipe yang stabil)
        df_eval = self.df[['user_id', 'boarding_house_id', 'rating']].dropna().copy()
        # Surprise bisa pakai raw id (string/angka), tapi konsisten itu penting
        df_eval['user_id'] = df_eval['user_id'].astype(str)
        df_eval['boarding_house_id'] = df_eval['boarding_house_id'].astype(str)
        try:
            df_eval['rating'] = pd.to_numeric(df_eval['rating'])
        except Exception as e:
            logger.error(f"Gagal konversi rating ke numerik: {e}")
            return None

        # Reader berdasarkan skala rating aktual
        min_r = float(df_eval['rating'].min())
        max_r = float(df_eval['rating'].max())
        if min_r == max_r:
            logger.error("Skala rating tidak valid (semua rating sama).")
            return None

        reader = Reader(rating_scale=(min_r, max_r))
        data = Dataset.load_from_df(df_eval[['user_id', 'boarding_house_id', 'rating']], reader)

        # Konfigurasi KNN (user-based cosine), set k dari argumen
        sim_options = {'name': 'cosine', 'user_based': True}
        logger.info(f"Mulai cross-validate: KNNBasic user_based=True, k={k}, cv={cv}, rating_scale=({min_r}, {max_r}), random_state={random_state}")

        if not use_manual:
            algo = KNNBasic(k=k, min_k=1, sim_options=sim_options, verbose=False)
            results = cross_validate(
                algo,
                data=data,
                measures=['RMSE', 'MAE'],
                cv=cv,
                verbose=False
            )
        else:
            # Manual KFold for reproducibility and custom stats
            from surprise.model_selection import KFold
            import time, math
            from statistics import mean
            kf = KFold(n_splits=cv, random_state=random_state, shuffle=True)
            results = { 'test_rmse': [], 'test_mae': [], 'fit_time': [], 'test_time': [] }
            for fold_i, (trainset, testset) in enumerate(kf.split(data)):
                algo = KNNBasic(k=k, min_k=1, sim_options=sim_options, verbose=False)
                t0 = time.time()
                algo.fit(trainset)
                fit_t = time.time() - t0
                t1 = time.time()
                preds = algo.test(testset)
                test_t = time.time() - t1
                abs_err = [abs(p.r_ui - p.est) for p in preds]
                sq_err = [(p.r_ui - p.est)**2 for p in preds]
                rmse = math.sqrt(mean(sq_err))
                mae = mean(abs_err)
                results['test_rmse'].append(rmse)
                results['test_mae'].append(mae)
                results['fit_time'].append(fit_t)
                results['test_time'].append(test_t)
                logger.info(f"Fold {fold_i+1}/{cv}: RMSE={rmse:.4f}, MAE={mae:.4f}, fit_time={fit_t:.3f}s, test_time={test_t:.3f}s")

        mean_rmse = sum(results['test_rmse']) / len(results['test_rmse'])
        mean_mae = sum(results['test_mae']) / len(results['test_mae'])
        std_rmse = pd.Series(results['test_rmse']).std() if len(results['test_rmse']) > 1 else 0.0
        std_mae = pd.Series(results['test_mae']).std() if len(results['test_mae']) > 1 else 0.0
        logger.info(
            "CV selesai. RMSE mean=%.4f (std=%.4f), MAE mean=%.4f (std=%.4f)",
            mean_rmse, std_rmse, mean_mae, std_mae
        )
        results['rmse_mean'] = mean_rmse
        results['mae_mean'] = mean_mae
        results['rmse_std'] = std_rmse
        results['mae_std'] = std_mae
        return results

    def fit(self):
        if self.df.empty:
            logger.warning("DataFrame is empty. Cannot fit the model without data.")
            return

        self.all_places = self.df['boarding_house_id'].unique().tolist()
        logger.info(f"Found {len(self.all_places)} unique boarding houses.")

        reader = Reader(rating_scale=(
            self.df['rating'].min(),
            self.df['rating'].max()
        ))
        data = Dataset.load_from_df(
            self.df[['user_id', 'boarding_house_id', 'rating']], reader
        )
        self.trainset = data.build_full_trainset()
        logger.info(f"Trainset built with {self.trainset.n_users} users and {self.trainset.n_items} items.")

        sim_options = {
            'name': 'cosine',
            'user_based': True
        }

        self.model = KNNBasic(sim_options=sim_options)
        self.model.fit(self.trainset)
        logger.info("KNNBasic model fitted successfully.")

    def recommend_places(self, user_id, k=5):
        if self.model is None:
            logger.error("Model has not been fitted yet. Call .fit() before recommending.")
            return pd.DataFrame(columns=['boarding_house_id', 'predicted_score'])
        rated = self.df[self.df['user_id'] == user_id]['boarding_house_id'].tolist()
        not_rated = [p for p in self.all_places if p not in rated]
        logger.debug(f"User {user_id} has rated: {rated}")
        logger.debug(f"Candidates for recommendation (not yet rated by {user_id}): {not_rated}")
        predictions = []
        for place in not_rated:
            try:
                pred = self.model.predict(user_id, place)
                logger.debug(f"Prediction for user {user_id} and place {place}: {pred.est:.2f}")
                predictions.append((place, pred.est))
            except Exception as e:
                logger.error(f"Failed predicting for user {user_id} and place {place}: {e}")

        recommendations = pd.DataFrame(predictions, columns=['boarding_house_id', 'predicted_score'])
        recommendations.sort_values(by='predicted_score', ascending=False, inplace=True)
        logger.info(f"Generated {len(recommendations)} recommendations for user {user_id}.")
        return recommendations.head(k)

    def save_model(self, filepath):
        try:
            with open(filepath, 'wb') as f:
                pickle.dump((self.model, self.trainset, self.df, self.all_places), f)
            logger.info(f"Model saved successfully to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save model to {filepath}: {e}")

    def load_model(self, filepath):
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, tuple):
                    if len(data) == 4:
                        self.model, self.trainset, self.df, self.all_places = data
                        logger.info(f"Model loaded successfully from {filepath} (full data).")
                    elif len(data) == 2:
                        self.model, self.trainset = data
                        self.df = pd.DataFrame() 
                        self.all_places = []    
                        logger.warning(f"Model loaded successfully from {filepath} (partial data - df and all_places are empty).")
                    else:
                        raise ValueError(f"Unexpected number of objects in pickle: {len(data)}")
                else:
                    raise TypeError("Pickle content is not a tuple")
        except FileNotFoundError:
            logger.error(f"Model file not found at {filepath}")
            raise
        except (pickle.UnpicklingError, EOFError) as e:
            logger.error(f"Failed to unpickle model from {filepath}: {e}")
            raise
        except Exception as e:
            logger.error(f"An unexpected error occurred while loading model from {filepath}: {e}")
            raise