from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import re

class DataPreprocessor:
    def __init__(self, text_column, label_column):
        self.text_column = text_column
        self.label_column = label_column

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'[^\w\s]', '', text)
        return text.strip()

    def preprocess(self, data):
        data[self.text_column] = data[self.text_column].apply(self.clean_text)
        return data

    def split_data(self, data, test_size=0.2, random_state=42):
        train_data, test_data = train_test_split(data, test_size=test_size, random_state=random_state)
        return train_data, test_data

    def encode_labels(self, data):
        labels = data[self.label_column].unique()
        label_mapping = {label: idx for idx, label in enumerate(labels)}
        data[self.label_column] = data[self.label_column].map(label_mapping)
        return data, label_mapping

    def process_data(self, data):
        cleaned_data = self.preprocess(data)
        train_data, test_data = self.split_data(cleaned_data)
        encoded_train_data, label_mapping = self.encode_labels(train_data)
        encoded_test_data, _ = self.encode_labels(test_data)
        return encoded_train_data, encoded_test_data, label_mapping