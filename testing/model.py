import pandas as pd
from collaborative_filtering.cf import CollaborativeFiltering

DATA_PATH = 'dataset/data_rating_clean.csv' 
def run_quantitative_evaluation():
    print("--- Memulai Proses Pengujian Kuantitatif (Evaluasi Model) ---")
    print("Tujuan: Mengukur akurasi algoritma menggunakan cross-validation.")

    try:
        df = pd.read_csv(DATA_PATH)
        print(f"Data berhasil dimuat dari: {DATA_PATH}")
    except FileNotFoundError:
        print(f"FATAL ERROR: File tidak ditemukan di '{DATA_PATH}'.")
        return
    cf_model = CollaborativeFiltering()
    cf_model.df = df
    k_to_evaluate = 30 
    num_folds = 5
    print(f"\nAkan menjalankan evaluasi untuk k={k_to_evaluate} dengan {num_folds}-fold cross-validation...")
    
    evaluation_results = cf_model.evaluate_model(k=k_to_evaluate, cv=num_folds)

    if evaluation_results:
        print("\n--- Hasil Detail per Fold ---")
        for i in range(num_folds):
            rmse_fold = evaluation_results['test_rmse'][i]
            mae_fold = evaluation_results['test_mae'][i]
            print(f"  Fold {i+1}: RMSE = {rmse_fold:.4f}, MAE = {mae_fold:.4f}")
        print("\n--- Ringkasan Hasil Evaluasi untuk Laporan ---")
        mean_rmse = evaluation_results['test_rmse'].mean()
        mean_mae = evaluation_results['test_mae'].mean()
        print(f"  - Metrik            : RMSE (Root Mean Squared Error)")
        print(f"  - Nilai Rata-rata   : {mean_rmse:.4f}")
        print(f"--------------------------------------------------")
        print(f"  - Metrik            : MAE (Mean Absolute Error)")
        print(f"  - Nilai Rata-rata   : {mean_mae:.4f}")
    else:
        print("Gagal menjalankan evaluasi model.")

    print("\n--- Proses Pengujian Kuantitatif Selesai ---")

if __name__ == '__main__':
    run_quantitative_evaluation()