from collaborative_filtering.cf import CollaborativeFiltering
from config import MODEL_PATH  

def run_qualitative_analysis():
    """
    Fungsi ini menjalankan analisis kualitatif mendalam pada model yang sudah jadi.
    Tidak memerlukan file .csv eksternal.
    """
    print("--- Memulai Proses Analisis Kualitatif Model Tersimpan ---")
    print(f"Tujuan: Menganalisis relevansi rekomendasi dari model '{MODEL_PATH}'.")

    cf_model = CollaborativeFiltering()

    try:
        cf_model.load_model(MODEL_PATH)
        print(f"Model berhasil dimuat dari '{MODEL_PATH}'.")
        if cf_model.df.empty:
            print("Error: Tidak ada data (DataFrame) yang ditemukan di dalam file model .pkl.")
            return

        sample_users = cf_model.df['user_id'].unique()[:3]
        # ketika ingin hanya menampilkan user tertentu
        sample_users = [12]
        
        if len(sample_users) == 0:
            print("Tidak ada pengguna yang bisa dijadikan sampel.")
            return
            
        print(f"\nAkan dilakukan studi kasus untuk {len(sample_users)} pengguna: {list(sample_users)}")
        
        for user_id in sample_users:
            print(f"--- Studi Kasus untuk Pengguna ID: {user_id} ---")
            
            history = cf_model.df[cf_model.df['user_id'] == user_id]
            # Jika user hanya memberi rating pada 2 boarding_house, tampilkan hanya 1 saja
            unique_boarding = history['boarding_house_id'].unique()
            if len(unique_boarding) == 2:
                history = history[history['boarding_house_id'] == unique_boarding[0]]
                
            print("\nRiwayat Rating Pengguna:")
            print(history[['boarding_house_id', 'rating']].to_string(index=False))

            recommendations = cf_model.recommend_places(user_id=user_id, k=5)
            
            print("\nHasil Rekomendasi:")
            if not recommendations.empty:
                print(recommendations.to_string(index=False))
            else:
                print("Tidak ada rekomendasi yang bisa dihasilkan (kemungkinan pengguna sudah menilai semua item).")
        

    except FileNotFoundError:
        print(f"FATAL ERROR: File model tidak ditemukan di '{MODEL_PATH}'.")
        print("Pastikan path di file config.py sudah benar.")
    except Exception as e:
        print(f"Terjadi error saat menjalankan analisis kualitatif: {e}")

    print("\n--- Proses Analisis Kualitatif Selesai ---")


if __name__ == '__main__':
    run_qualitative_analysis()