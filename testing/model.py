from pathlib import Path
import pandas as pd
from collaborative_filtering.cf import CollaborativeFiltering
from surprise import NormalPredictor, Dataset as SDataset, Reader
from surprise.model_selection import KFold
import math, json, datetime

# ROOT project = folder yang berisi 'testing', 'collaborative_filtering', dan 'dataset'
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "data_cleaned.csv"

def run_quantitative_evaluation():
    print("--- Memulai Proses Pengujian Kuantitatif (Evaluasi Model) ---")
    print("Tujuan: Mengukur akurasi algoritma menggunakan cross-validation.")
    print(f"Mencoba memuat data dari: {DATA_PATH}")

    if not DATA_PATH.exists():
        print(f"FATAL ERROR: File tidak ditemukan di '{DATA_PATH}'.")
        # Optional: bantu debug dengan menampilkan isi folder dataset
        ds = PROJECT_ROOT / "dataset"
        if ds.exists():
            print("Isi folder 'dataset':", [p.name for p in ds.iterdir()])
        return

    df = pd.read_csv(DATA_PATH)
    print(f"Data berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")

    # Ringkasan dataset
    print("\nRingkasan Dataset:")
    n_users = df['user_id'].nunique()
    n_items = df['boarding_house_id'].nunique()
    sparsity = df.shape[0] / (n_users * n_items) if n_users and n_items else 0
    print(f"  - Jumlah user unik  : {n_users}")
    print(f"  - Jumlah item unik  : {n_items}")
    print(f"  - Sparsity (kepadataan) : {sparsity*100:.2f}%")

    cf_model = CollaborativeFiltering()
    cf_model.df = df  # set data untuk evaluasi

    k_to_evaluate = 30
    num_folds = 5
    print(f"\nAkan menjalankan evaluasi untuk k={k_to_evaluate} dengan {num_folds}-fold cross-validation...")

    evaluation_results = cf_model.evaluate_model(k=k_to_evaluate, cv=num_folds, random_state=42, use_manual=False)

    if evaluation_results is not None:
        print("\n--- Hasil Detail per Fold ---")
        for i in range(num_folds):
            rmse_fold = evaluation_results['test_rmse'][i]
            mae_fold = evaluation_results['test_mae'][i]
            print(f"  Fold {i+1}: RMSE = {rmse_fold:.4f}, MAE = {mae_fold:.4f}")

        mean_rmse = evaluation_results.get('rmse_mean', pd.Series(evaluation_results['test_rmse']).mean())
        mean_mae = evaluation_results.get('mae_mean', pd.Series(evaluation_results['test_mae']).mean())
        std_rmse = evaluation_results.get('rmse_std', pd.Series(evaluation_results['test_rmse']).std())
        std_mae = evaluation_results.get('mae_std', pd.Series(evaluation_results['test_mae']).std())

        print("\n--- Ringkasan Hasil Evaluasi (Utama) ---")
        print(f"  - RMSE mean ± std : {mean_rmse:.4f} ± {std_rmse:.4f}")
        print(f"  - MAE  mean ± std : {mean_mae:.4f} ± {std_mae:.4f}")

        # Baseline NormalPredictor
        print("\n--- Baseline NormalPredictor (Pembanding) ---")
        reader = Reader(rating_scale=(df['rating'].min(), df['rating'].max()))
        data_surprise = SDataset.load_from_df(df[['user_id','boarding_house_id','rating']], reader)
        kf = KFold(n_splits=num_folds, random_state=42, shuffle=True)
        baseline_rmse, baseline_mae = [], []
        for trainset, testset in kf.split(data_surprise):
            algo_b = NormalPredictor()
            algo_b.fit(trainset)
            preds = algo_b.test(testset)
            abs_err = [abs(p.r_ui - p.est) for p in preds]
            sq_err = [(p.r_ui - p.est)**2 for p in preds]
            baseline_mae.append(sum(abs_err)/len(abs_err))
            baseline_rmse.append(math.sqrt(sum(sq_err)/len(sq_err)))
        b_rmse_mean = sum(baseline_rmse)/len(baseline_rmse)
        b_mae_mean = sum(baseline_mae)/len(baseline_mae)
        print(f"  - RMSE baseline mean : {b_rmse_mean:.4f}")
        print(f"  - MAE  baseline mean : {b_mae_mean:.4f}")

        # Perbandingan
        delta_rmse = b_rmse_mean - mean_rmse
        delta_mae = b_mae_mean - mean_mae
        print("\n--- Perbaikan dibanding baseline ---")
        print(f"  - Improvement RMSE : {delta_rmse:.4f} (positif berarti lebih baik)")
        print(f"  - Improvement MAE  : {delta_mae:.4f} (positif berarti lebih baik)")

        # Simpan ringkasan ke file JSON & CSV (opsional)
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = PROJECT_ROOT / 'testing' / 'results'
        out_dir.mkdir(parents=True, exist_ok=True)
        # Pastikan semua bisa diserialisasi json (list native & float)
        fold_rmse_list = [float(x) for x in evaluation_results['test_rmse']]
        fold_mae_list = [float(x) for x in evaluation_results['test_mae']]
        summary = {
            'k': int(k_to_evaluate),
            'cv': int(num_folds),
            'n_users': int(n_users),
            'n_items': int(n_items),
            'sparsity_percent': float(sparsity*100),
            'rmse_mean': float(mean_rmse),
            'rmse_std': float(std_rmse),
            'mae_mean': float(mean_mae),
            'mae_std': float(std_mae),
            'baseline_rmse_mean': float(b_rmse_mean),
            'baseline_mae_mean': float(b_mae_mean),
            'improvement_rmse': float(delta_rmse),
            'improvement_mae': float(delta_mae),
            'fold_rmse': fold_rmse_list,
            'fold_mae': fold_mae_list
        }
        json_path = out_dir / f'eval_summary_{timestamp}.json'
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        csv_path = out_dir / f'eval_folds_{timestamp}.csv'
        pd.DataFrame({ 'rmse': evaluation_results['test_rmse'], 'mae': evaluation_results['test_mae'] }).to_csv(csv_path, index=False)
        print(f"\nFile hasil disimpan: \n  - {json_path.name}\n  - {csv_path.name}")
    else:
        print("Gagal menjalankan evaluasi model.")

    print("\n--- Proses Pengujian Kuantitatif Selesai ---")

if __name__ == '__main__':
    run_quantitative_evaluation()
