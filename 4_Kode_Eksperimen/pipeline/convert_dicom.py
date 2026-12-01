import os
import numpy as np
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import cv2


def convert_dicom_to_png(input_dir, output_dir, target_size=(299, 299)):
    """
    Mencari semua file DICOM di input_dir, mengkonversinya ke PNG (8-bit grayscale),
    dan menyimpannya di output_dir dengan ukuran target_size.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Mencari file DICOM di: {input_dir}...")

    count = 0
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".dcm"):
                dicom_path = os.path.join(root, file)
                try:
                    # Baca file DICOM
                    ds = pydicom.dcmread(dicom_path)

                    # Terapkan VOI LUT jika ada (untuk mendapatkan kontras yang benar seperti dilihat dokter)
                    if "WindowWidth" in ds and "WindowCenter" in ds:
                        image_2d = apply_voi_lut(ds.pixel_array, ds)
                    else:
                        image_2d = ds.pixel_array

                    # Normalisasi nilai pixel ke rentang 0-255
                    image_2d = image_2d - np.min(image_2d)
                    if np.max(image_2d) != 0:
                        image_2d = image_2d / np.max(image_2d)
                    image_2d = (image_2d * 255).astype(np.uint8)

                    # Invert warna jika Photometric Interpretation adalah MONOCHROME1
                    # (Pada X-ray, tulang seharusnya putih (MONOCHROME2). Jika MONOCHROME1, tulang jadi hitam)
                    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
                        image_2d = 255 - image_2d

                    # Resize ke 299x299 (sama dengan resolusi Dataset 1 COVID-19 Radiography DB)
                    image_2d_resized = cv2.resize(
                        image_2d, target_size, interpolation=cv2.INTER_AREA
                    )

                    # Buat nama file unik berdasarkan Patient ID dan Instance Number
                    patient_id = str(
                        getattr(ds, "PatientID", f"unknown_{count}")
                    ).replace(" ", "_")
                    instance_num = str(getattr(ds, "InstanceNumber", count))

                    output_filename = f"{patient_id}_{instance_num}.png"
                    output_path = os.path.join(output_dir, output_filename)

                    # Simpan sebagai PNG
                    cv2.imwrite(output_path, image_2d_resized)
                    count += 1

                    if count % 100 == 0:
                        print(f"Berhasil mengkonversi {count} gambar...")

                except Exception as e:
                    print(f"Gagal memproses {dicom_path}: {str(e)}")

    print(f"Selesai! Total {count} file DICOM berhasil dikonversi ke format PNG.")
    print(f"File tersimpan di folder: {output_dir}")


if __name__ == "__main__":
    # Path folder dataset MIDRC yang masih berformat DICOM
    INPUT_FOLDER = r"D:\UPJ\JURNAL SINTA (BARU)\MIDRC-RICORD-1C"

    # Path folder baru untuk menyimpan hasil konversi ke PNG
    OUTPUT_FOLDER = r"D:\UPJ\JURNAL SINTA (BARU)\MIDRC_PNG_299x299"

    print(
        "Memulai proses konversi. Pastikan library pydicom dan opencv-python sudah terinstal."
    )
    print("Jika belum, jalankan: pip install pydicom opencv-python")
    convert_dicom_to_png(INPUT_FOLDER, OUTPUT_FOLDER)
