
import joblib

# Učitavanje sačuvanog modela
saved_model = joblib.load('product_category_model.pkl')

model = saved_model['model']
tfidf = saved_model['tfidf']

print("PRODUCT CATEGORY PREDICTION")
print("---------------------------")

while True:
    title = input("\nUnesite naziv proizvoda (ili 'exit' za kraj): ")

    if title.lower() == 'exit':
        print("Program je zavrsen.")
        break

    if not title.strip():
        print("Molimo unesite naziv proizvoda.")
        continue

    # Pretvaranje naziva proizvoda u TF-IDF format
    title_vector = tfidf.transform([title])

    # Predvidjanje kategorije
    prediction = model.predict(title_vector)

    print("Predvidjena kategorija:", prediction[0])
