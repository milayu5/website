import numpy as np

def geiger_location(stations, t_obs, v, initial_guess, max_iter=10, tolerance=1e-5):
    """
    Program Penentuan Episenter (2D) menggunakan Metode Geiger.
    
    Parameters:
    stations : list of tuples atau array, koordinat stasiun (X, Y) dalam km
    t_obs    : list atau array, waktu tiba gelombang seismik (detik) pada tiap stasiun
    v        : float, kecepatan gelombang seismik (km/detik)
    initial_guess: tuple, tebakan awal (x0, y0, t0) -> (km, km, detik)
    max_iter : int, jumlah iterasi maksimal
    tolerance: float, batas toleransi perubahan RMS error untuk berhenti
    """
    # Inisialisasi
    x0, y0, t0 = initial_guess
    stations = np.array(stations)
    t_obs = np.array(t_obs)
    N = len(stations)
    
    print(f"{'Iterasi':<10} | {'x0 (km)':<15} | {'y0 (km)':<15} | {'ERMS (detik)':<15}")
    print("-" * 65)
    
    prev_rms = float('inf')
    
    for i in range(max_iter + 1):
        # Hitung jarak dan waktu kalkulasi
        dx = stations[:, 0] - x0
        dy = stations[:, 1] - y0
        distances = np.sqrt(dx**2 + dy**2)
        
        t_cal = t0 + (distances / v)
        
        # Hitung residual (r = t_obs - t_cal)
        r = t_obs - t_cal
        
        # Hitung Error RMS
        erms = np.sqrt(np.mean(r**2))
        
        # Cetak hasil iterasi saat ini
        print(f"{i:<10} | {x0:<15.2f} | {y0:<15.2f} | {erms:<15.5f}")
        
        # Cek kriteria berhenti (konvergensi)
        if abs(prev_rms - erms) < tolerance and i > 0:
            print("-" * 65)
            print("Konvergensi tercapai!")
            break
            
        prev_rms = erms
        
        # Matriks Jacobian (G)
        # Turunan parsial terhadap x0, y0, dan t0
        dt_dx0 = -dx / (v * distances)
        dt_dy0 = -dy / (v * distances)
        dt_dt0 = np.ones(N)
        
        G = np.column_stack((dt_dx0, dt_dy0, dt_dt0))
        
        # Inversi Least Squares: m = (G^T * G)^(-1) * G^T * r
        G_inv = np.linalg.inv(G.T @ G) @ G.T
        m = G_inv @ r
        
        # Update tebakan lokasi dan waktu
        x0 += m[0]
        y0 += m[1]
        t0 += m[2]

# --- CONTOH PENGGUNAAN (MOCK DATA) ---
# Silakan ganti data di bawah ini dengan data asli Anda!

# 1. Koordinat stasiun (X, Y) dalam km
data_stasiun = [
    (0.0, 0.0),
    (50.0, 0.0),
    (25.0, 50.0),
    (0.0, 50.0)
]

# 2. Kecepatan gelombang seismik (km/detik)
kecepatan_v = 5.0

# 3. Waktu tiba gelombang P (detik) hasil pengamatan
waktu_tiba = [
    10.0, 
    11.2, 
    10.5, 
    12.0
]

# 4. Tebakan awal (x0, y0, t0) -> perhatikan t0 (waktu asal)
# Di gambar, Iterasi 0 mulai dari x0=10.00, y0=10.00
tebakan_awal = (10.0, 10.0, 0.0)

if __name__ == "__main__":
    print("MOHON PERHATIAN: Data di bawah ini adalah data contoh.")
    print("Silakan ubah variabel data_stasiun, kecepatan_v, dan waktu_tiba sesuai data Anda.\n")
    geiger_location(data_stasiun, waktu_tiba, kecepatan_v, tebakan_awal, max_iter=5)
