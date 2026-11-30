import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import numpy as np
from sklearn.decomposition import PCA
import re
import string
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# Download necessary NLTK resources for tokenization and lemmatization
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('averaged_perceptron_tagger')
# nltk.download('wordnet')

# Function to convert POS tags to WordNet format for lemmatization
def get_wordnet_pos(tag):
    # Convert POS tag to format recognized by WordNetLemmatizer
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # Default to noun if no specific match

# Clean and preprocess text data
def clean_and_preprocess(df, text_column='text'):
    # Clean and preprocess text data in a DataFrame
    
    # Remove rows with missing values
    df_cleaned = df.dropna().copy()
    
    # Remove HTML tags and special characters from all text columns
    for column in df_cleaned.select_dtypes(include=['object']).columns:
        df_cleaned[column] = df_cleaned[column].str.replace(r'<.*?>', '', regex=True)  # Remove HTML tags
        df_cleaned[column] = df_cleaned[column].str.replace(r'[^A-Za-z0-9\s.,!?\'\"-]', '', regex=True)  # Keep only alphanumeric and common punctuation

    # Remove rows with empty text after cleaning
    df_cleaned = df_cleaned[df_cleaned[text_column].str.strip() != '']

    # Initialize lemmatizer and other preprocessing tools
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    translator = str.maketrans('', '', string.punctuation)

    for i, text in df_cleaned[text_column].items():
        text_no_punct = text.translate(translator)  # Remove punctuation
        text_lower = text_no_punct.lower()  # Convert to lowercase
        tokens = word_tokenize(text_lower)  # Tokenize text
        filtered_tokens = [word for word in tokens if word not in stop_words]  # Remove stopwords
        pos_tagged_tokens = pos_tag(filtered_tokens)  # Get POS tags
        lemmatized_tokens = [
            lemmatizer.lemmatize(token, get_wordnet_pos(tag)) for token, tag in pos_tagged_tokens
        ]  # Lemmatize tokens based on POS
        preprocessed_text = ' '.join(lemmatized_tokens)  # Join tokens back to text
        df_cleaned.at[i, text_column] = preprocessed_text  # Update preprocessed text in DataFrame

    return df_cleaned

# Load dataset from CSV file
file_path = 'bbc.csv'
df_original = pd.read_csv(file_path)

# Temporarily rename columns for consistent processing
df = df_original.rename(columns={'type': 'label', 'Ratings': 'label', 'posts': 'text', 'Reviews': 'text'})

# Preprocess text data in the DataFrame
data = clean_and_preprocess(df, text_column='text')

# Split data into features (X) and target labels (y)
X = data['text']
y = data['label']
label_counts = y.value_counts()  # Count of each label for reference

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorize text data using TF-IDF (Term Frequency-Inverse Document Frequency)
vectorizer = TfidfVectorizer(
    stop_words='english',  # Remove English stopwords
    max_df=0.90,           # Ignore words that appear in more than 90% of documents
    min_df=5,              # Keep words that appear in at least 5 documents
    ngram_range=(1, 2),    # Use unigrams and bigrams
    max_features=8500,     # Limit vocabulary size to 8500 words
    sublinear_tf=True,     # Apply sublinear TF scaling
    norm='l2'              # Apply L2 normalization
)

# Fit and transform training data; transform test data using learned vocabulary
X_train = vectorizer.fit_transform(X_train).toarray()
X_test = vectorizer.transform(X_test).toarray()

# Encode labels to numerical format
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
y_test = label_encoder.transform(y_test)

# Train Support Vector Machine (SVM) model with a linear kernel
svm_model = SVC(kernel='linear')  # 'linear' kernel is suitable for high-dimensional sparse data
svm_model.fit(X_train, y_train)

# Make predictions on the test set
y_pred_svm = svm_model.predict(X_test)

# Evaluate model performance
accuracy_svm = accuracy_score(y_test, y_pred_svm)  # Calculate accuracy
classification_rep_svm = classification_report(y_test, y_pred_svm)  # Generate classification report

print(f"SVM Accuracy: {accuracy_svm}")
print(f"SVM Classification Report:\n{classification_rep_svm}")

# Plot confusion matrix to evaluate classification performance
conf_matrix = confusion_matrix(y_test, y_pred_svm)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.title("Confusion Matrix")
plt.show()