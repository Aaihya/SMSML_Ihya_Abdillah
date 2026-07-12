# Bukti Serving
Folder ini berisi screenshot bukti serving model via FastAPI.

## Cara Menjalankan Serving:
1. Pastikan model sudah di-train terlebih dahulu (jalankan preprocessing lalu modelling)
2. Masuk ke folder "Monitoring dan Logging"
3. Jalankan: `uvicorn 7.Inference:app --host 0.0.0.0 --port 8000`
4. Buka browser: http://localhost:8000/docs (Swagger UI)
5. Screenshot halaman Swagger UI dan respons predict
6. Simpan screenshot di folder ini
