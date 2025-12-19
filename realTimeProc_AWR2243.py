import traceback
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import fpga_udp as radar
from mmwave.dataloader import DCA1000

# ===========================================================================
# MANUAL CONFIGURATION
# ===========================================================================
HARDCODED_PARAMS = {
    'chirps': 16,      # Loops per frame
    'tx': 3,           # Number of TX antennas (MIMO)
    'rx': 4,           # Number of RX antennas
    'samples': 256,    # ADC Samples per chirp
    'IQ': 2            # Complex data (I+Q)
}

PROCESS_CFG = {
    "n_fft_range": 256,
    "n_fft_doppler": 128,
    "n_fft_angle": 64,
    "window_range": "hann",
    "window_doppler": "hann",
    "log_dynamic_range_dB": 40,
    "threshold_dB": 15,
    "dbscan_eps": 1.5,
    "dbscan_minpts": 3,
    "c": 3e8,
    "slope_MHz_us": 99.98,     
    "adc_samp_rate_MHz": 10.0, 
    "start_freq_GHz": 77
}

# Plotting Limits
CALC_MAX_RANGE = (3e8 * PROCESS_CFG['adc_samp_rate_MHz']*1e6) / (2 * PROCESS_CFG['slope_MHz_us']*1e12)
DISPLAY_MAX_VEL = 6.0 

# ===========================================================================

class RealTimeVisualizer:
    def __init__(self):
        plt.ion()
        self.fig, (self.ax_rd, self.ax_ra) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Range-Doppler Map (Corrected Orientation: Range=Y, Velocity=X, 0=Center)
        self.im_rd = self.ax_rd.imshow(
            np.zeros((PROCESS_CFG["n_fft_range"], PROCESS_CFG["n_fft_doppler"])),
            aspect='auto', 
            origin='upper', 
            cmap='jet', 
            vmin=80, vmax=160,
            extent=[-DISPLAY_MAX_VEL, DISPLAY_MAX_VEL, CALC_MAX_RANGE, 0]
        )
        self.ax_rd.set_title("Range-Doppler")
        self.ax_rd.set_xlabel("Velocity (m/s)") 
        self.ax_rd.set_ylabel("Range (m)")      

        # Range-Angle Scatter
        self.sc_centroids = self.ax_ra.scatter([], [], c='red', s=150, marker='X', edgecolors='black', label="Tracked")
        self.sc_raw = self.ax_ra.scatter([], [], c='gray', s=10, alpha=0.5, label="Raw")
        self.ax_ra.set_xlim(-90, 90)
        self.ax_ra.set_ylim(0, CALC_MAX_RANGE)
        self.ax_ra.set_title("Object Centroids")
        self.ax_ra.grid(True, alpha=0.3)
        self.ax_ra.legend(loc="upper right")

    def update(self, rd_data, centroids, raw_dets):
        # We wrap this in a try-block. 
        # If the user closes the window, plt errors out. We catch it and return False.
        try:
            self.im_rd.set_data(rd_data)
            
            if len(centroids) > 0: self.sc_centroids.set_offsets(centroids)
            else: self.sc_centroids.set_offsets(np.empty((0, 2)))
            
            if len(raw_dets) > 0: self.sc_raw.set_offsets(raw_dets)
            else: self.sc_raw.set_offsets(np.empty((0, 2)))
            
            self.fig.canvas.flush_events()
            return True # Plot updated successfully
        except Exception:
            return False # Window was closed

def safe_reshape_frame(raw_data, params):
    frame_size = (params['chirps'] * params['tx'] * params['rx'] * params['samples'] * params['IQ'])
    
    if raw_data.size < frame_size:
        return None

    num_valid_frames = raw_data.size // frame_size
    clean_data = raw_data[:num_valid_frames * frame_size]
    
    reshaped = clean_data.reshape(num_valid_frames,
                                  params['chirps'],
                                  params['tx'],
                                  params['samples'],
                                  params['IQ'],
                                  params['rx'])
    return reshaped

def process_frame(adc_data, params):
    nR, nD, nA = PROCESS_CFG["n_fft_range"], PROCESS_CFG["n_fft_doppler"], PROCESS_CFG["n_fft_angle"]
    
    # 1. Range FFT
    wR = np.hanning(adc_data.shape[2]).astype(np.float32)
    cube_r = np.fft.fft(adc_data * wR[None, None, :, None], n=nR, axis=2)
    
    # Static Clutter Removal (Active)
    cube_r = cube_r - np.mean(cube_r, axis=0, keepdims=True)

    # 2. Doppler FFT
    wD = np.hanning(adc_data.shape[0]).astype(np.float32)
    cube_rd = np.fft.fft(cube_r * wD[:, None, None, None], n=nD, axis=0)
    cube_rd = np.fft.fftshift(cube_rd, axes=0)
    
    # 3. Virtual Array Integration
    cube_rd = np.transpose(cube_rd, (0, 2, 1, 3))
    cube_virt = cube_rd.reshape(nD, nR, -1)
    
    # Magnitude Map
    mag_map = np.sum(np.abs(cube_virt), axis=2)
    mag_db = 20 * np.log10(mag_map + 1e-9)
    
    # 4. Silence Check
    if np.max(mag_db) < 100:
        return mag_db.T, np.empty((0, 2)), np.empty((0, 2))
    
    # 5. Angle Estimation
    det_mask = mag_db > (np.max(mag_db) - PROCESS_CFG["threshold_dB"])
    d_idxs, r_idxs = np.where(det_mask)
    
    raw_points = []
    snr_vals = []
    
    c = 3e8
    fs = params['adc_samp_rate_MHz'] * 1e6
    slope = params['slope_MHz_us'] * 1e12
    range_res = c * fs / (2 * slope * nR)

    for k in range(len(d_idxs)):
        d = int(d_idxs[k])
        r = int(r_idxs[k])
        
        spatial_vec = cube_virt[d, r, :]
        ang_spec = np.fft.fftshift(np.fft.fft(spatial_vec, n=nA))
        peak_idx = np.argmax(np.abs(ang_spec))
        
        sine_theta = np.clip((peak_idx - nA/2) / (nA/2), -1, 1)
        ang_deg = np.arcsin(sine_theta) * (180/np.pi)
        
        raw_points.append([ang_deg, r * range_res])
        snr_vals.append(mag_db[d, r])

    # 6. DBSCAN Clustering
    centroids = []
    if len(raw_points) > 0:
        raw_points = np.array(raw_points)
        ang_rad = np.deg2rad(raw_points[:,0])
        x = raw_points[:,1] * np.sin(ang_rad)
        y = raw_points[:,1] * np.cos(ang_rad)
        pts_cart = np.column_stack((x, y))
        
        try:
            db = DBSCAN(eps=PROCESS_CFG["dbscan_eps"], min_samples=PROCESS_CFG["dbscan_minpts"]).fit(pts_cart)
            
            for lbl in set(db.labels_) - {-1}:
                mask = db.labels_ == lbl
                weights = snr_vals[mask]
                c_x = np.average(pts_cart[mask, 0], weights=weights)
                c_y = np.average(pts_cart[mask, 1], weights=weights)
                
                c_range = np.sqrt(c_x**2 + c_y**2)
                c_angle = np.rad2deg(np.arctan2(c_x, c_y))
                centroids.append([c_angle, c_range])
        except Exception:
            pass

    return mag_db.T, np.array(centroids), np.array(raw_points)

# ===========================================================================
# MAIN EXECUTION
# ===========================================================================
dca = None
vis = RealTimeVisualizer()
thread_started = False

try:
    dca = DCA1000()
    print("Resetting Hardware...")
    dca.reset_radar()
    dca.reset_fpga()
    time.sleep(1)
    
    radar.AWR2243_init("configFiles/AWR2243_mmwaveconfig.txt")
    dca.config_fpga("configFiles/cf.json")
    dca.config_record("configFiles/cf.json")
    
    print(f"Using Manual Config: {HARDCODED_PARAMS}")

    print("Sending Frame Config (Infinite)...")
    radar.AWR2243_setFrameCfg(0)
    time.sleep(0.5)

    input("Press ENTER to start stream...")

    print("Starting Stream...")
    dca.stream_start()
    time.sleep(0.5) 
    
    print("Starting Radar Sensor...")
    radar.AWR2243_sensorStart()
    
    dca.fastRead_in_Cpp_thread_start(16)
    thread_started = True

    print("Capture Started. Press Ctrl+C to stop.")
    
    while True:
        raw_data = dca.fastRead_in_Cpp_thread_get(1, verbose=False, sortInC=True)
        if raw_data is None: continue

        cube = safe_reshape_frame(raw_data, HARDCODED_PARAMS)
        if cube is None: continue
        
        cube = np.transpose(cube, (0, 1, 2, 5, 3, 4))
        cplx = (1j * cube[..., 1] + cube[..., 0]).astype(np.complex64)
        frame_data = np.transpose(cplx[0], (0, 1, 3, 2))

        rd, cent, raw = process_frame(frame_data, PROCESS_CFG)
        
        # KEY FIX: If update returns False (window closed), break the loop gracefully
        if not vis.update(rd, cent, raw):
            print("Visualizer closed. Stopping...")
            break

except KeyboardInterrupt:
    print("\nStopping...")
except Exception as e:
    traceback.print_exc()
finally:
    print("Cleaning up...")
    radar.AWR2243_sensorStop()
    radar.AWR2243_waitSensorStop()
    if dca:
        if thread_started:
            try: dca.fastRead_in_Cpp_thread_stop()
            except: pass
        try: dca.stream_stop()
        except: pass
        dca.close()
    radar.AWR2243_poweroff()
    print("Done.")
