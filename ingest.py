import sqlite3
import json
import os
import glob
from foundry_local_sdk import Configuration, FoundryLocalManager


def chunk_text_with_overlap(text, chunk_size=150, overlap=25):
    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk_words = words[i: i + chunk_size]
        chunk_text = " ".join(chunk_words)
        chunks.append(chunk_text)

        if i + chunk_size >= len(words):
            break

    return chunks


# SDK Configuration
print("Foundry Local SDK Başlatılıyor...")
config = Configuration(app_name="microsoft_intern_prog")
FoundryLocalManager.initialize(config)
manager = FoundryLocalManager.instance

# Embedding Model
print("Embedding modeli hazırlanıyor (İlk seferde indirebilir, lütfen bekleyin)...")
embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")
embedding_model.load()
embedding_client = embedding_model.get_embedding_client()

# Database cleanup
# Database cleanup
connection = sqlite3.connect("data/rag_data.db")
cursor = connection.cursor()

# 1. Önce tablo yoksa şemasını kuruyoruz (HATA ÇÖZÜMÜ)
cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        content TEXT,
        embedding TEXT
    )
""")

# 2. Şimdi güvenle içini temizleyebiliriz
cursor.execute("DELETE FROM documents")
# File chunking
kb_folder = os.path.join("data", "knowledge_base")
search_path = os.path.join(kb_folder, "*.txt")
file_list = glob.glob(search_path)

if not file_list:
    print(f"\n[HATA] '{kb_folder}' klasöründe işlenecek .txt dosyası bulunamadı!")
    print("Lütfen dosyaları doğru klasöre yüklediğinizden emin olun.")
    connection.close()
    embedding_model.unload()
    exit()

print(f"\n[INFO] Toplam {len(file_list)} döküman dosyası bulundu. İşleme başlıyor...\n")

total_chunks_saved = 0

for file_path in file_list:
    file_name = os.path.basename(file_path)
    print(f"📖 {file_name} okunuyor ve parçalanıyor...")

    with open(file_path, encoding="utf8") as f:
        file_content = f.read()

    chunks = chunk_text_with_overlap(file_content, chunk_size=150, overlap=25)
    print(f"   -> {len(chunks)} adet örtüşmeli parça üretildi. Vektörler hesaplanıyor...")


    if chunks: 
        response = embedding_client.generate_embeddings(chunks)

        for i, item in enumerate(response.data):
            text_chunk = chunks[i]
            vector_json = json.dumps(item.embedding)
            cursor.execute(
                "INSERT INTO documents (content, embedding) VALUES (?, ?)",
                (text_chunk, vector_json)
            )
        total_chunks_saved += len(chunks)

connection.commit()
connection.close()
embedding_model.unload()

print(f"\n🎉 BAŞARILI: Toplam {total_chunks_saved} adet akıllı parça vektörleriyle birlikte SQLite veritabanına gömüldü!")