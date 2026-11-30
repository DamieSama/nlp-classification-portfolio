import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset from CSV file
file_path = 'bbc.csv'
df = pd.read_csv(file_path)

# Temporarily rename columns for consistency in accessing data
data = df.rename(columns={'type': 'label','Ratings': 'label', 'posts': 'text', 'Reviews': 'text'})

# Extract text and label columns
texts = data['text'].tolist()  # List of texts (documents) for input
categories = data['label'].tolist()  # List of labels (categories) for classification

# Set parameters for model configuration
vocab_size = 10000         # Maximum vocabulary size (number of unique words)
embedding_dim = 128        # Dimension of the embedding layer
maxlen = 600               # Maximum sequence length (number of words per document)

# Text preprocessing and sequence padding
tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")  # Initialize tokenizer
tokenizer.fit_on_texts(texts)  # Create word index based on training texts
sequences = tokenizer.texts_to_sequences(texts)  # Convert texts to sequences of integers
padded_sequences = pad_sequences(sequences, maxlen=maxlen, padding='post')  # Pad sequences to maxlen

# Label encoding (converting text labels to numerical format)
label_encoder = LabelEncoder()  # Initialize label encoder
labels = label_encoder.fit_transform(categories)  # Encode labels as integers
class_names = [str(cls) for cls in label_encoder.classes_]  # List of class names
num_classes = len(label_encoder.classes_)  # Number of unique classes

# Split data into training and test sets (80% train, 20% test)
x_train, x_test, y_train, y_test = train_test_split(padded_sequences, labels, test_size=0.2, random_state=42)

# Build a CNN model for multi-class text classification
model = Sequential()
model.add(Embedding(vocab_size, embedding_dim, input_length=maxlen))  # Embedding layer for text vectorization
model.add(Conv1D(filters=128, kernel_size=5, activation='relu'))  # Convolutional layer with ReLU activation
model.add(GlobalMaxPooling1D())  # Global max pooling to reduce spatial dimensions
model.add(Dropout(0.5))  # Dropout layer to prevent overfitting
model.add(Dense(64, activation='relu'))  # Fully connected layer with ReLU activation
model.add(Dropout(0.5))  # Additional dropout layer
model.add(Dense(num_classes, activation='softmax'))  # Output layer with softmax for multi-class classification

# Compile the model with loss, optimizer, and evaluation metrics
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Define callbacks for early stopping and learning rate reduction
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)  # Stop if validation loss does not improve for 3 epochs
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5)  # Reduce learning rate if validation loss plateaus

# Train the model
model.fit(x_train, y_train, batch_size=32, epochs=20, validation_data=(x_test, y_test), callbacks=[early_stopping, reduce_lr])

# Make predictions and evaluate the model on the test set
predictions = model.predict(x_test)  # Get predicted probabilities for each class
predicted_classes = np.argmax(predictions, axis=1)  # Convert probabilities to predicted class labels

# Calculate confusion matrix to evaluate classification performance
cm = confusion_matrix(y_test, predicted_classes)
print("Confusion Matrix:")
print(cm)

# Visualize the confusion matrix as a heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Generate a classification report for precision, recall, and F1-score
report = classification_report(y_test, predicted_classes, target_names=class_names)
print("Classification Report:")
print(report)
