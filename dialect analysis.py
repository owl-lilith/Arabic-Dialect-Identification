# %% [markdown]
# <h1 style="text-align: center;">Arabic Dialect Identification<h1>

# %% [markdown]
# Prepare libraries

# %%
import os
import re
import nltk
import json
import joblib
import gensim
import string
import pyarrow
import openpyxl
import arabic_reshaper
import keras

import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
import matplotlib.pyplot as plt

from collections import Counter
from wordcloud import WordCloud
from bidi.algorithm import get_display

from scipy import sparse
from scipy.sparse import csr_matrix

from nltk.corpus import stopwords
from nltk import bigrams, trigrams
from nltk.stem.isri import ISRIStemmer
from nltk.tokenize import word_tokenize

from sklearn.manifold import TSNE
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers.schedules import ExponentialDecay

from keras import regularizers
from keras.utils import to_categorical
from keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense
from keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, MaxPooling1D, Flatten, InputLayer, Input, Reshape, Dropout

from gensim.models import FastText
from gensim.models import TfidfModel
from gensim.corpora import Dictionary
from gensim.models import KeyedVectors

from matplotlib import font_manager as fm

stemmer = ISRIStemmer()
stopwords_arabic = stopwords.words('arabic')


# %%

comparison_table = {}

comparison_table['question_step_number'] = []
comparison_table['model_name'] = []
comparison_table['features'] = []
comparison_table['model_parameters'] = []
comparison_table['preprocessing_methods'] = []
comparison_table['accuracy'] = []
comparison_table['balance_accuracy'] = []
comparison_table['f1_score'] = []

# %% [markdown]
# # مهمة 01  : تحميل البيانات

# %% [markdown]
# ## [1.1]

# %%
# MADAR data frame
folder = os.listdir('MADAR/data/')
tsv_files = [file for file in folder]

data_frames = []
for tsv_file in tsv_files:
    df = pd.read_csv('MADAR/data/' + tsv_file, sep='\t')
    data_frames.append(df)

madar_df = pd.concat(data_frames, ignore_index=True)

madar_df.rename(columns={'lang': 'city'}, inplace=True)
madar_df.rename(columns={'sent': 'text'}, inplace=True)


madar_train_df = madar_df[madar_df['split'].str.endswith('train')]
madar_validation_df = madar_df[madar_df['split'].str.endswith('dev')]
madar_test_df = madar_df[madar_df['split'].str.endswith('test')]

# %% [markdown]
# <div dir="rtl">تحميل مجموعة البيانات `MADAR` وتغيير اسماء الـ `Columns` فيها لتجهيزها للدمج لاحقاً وتقسيم البيانات فيها إلى مجموعة (تدريب `train`، تحقق `validation`، اختبار `test`)
# </div>
# 
# <div dir="rtl">
# تغيير اسم العامود `lang` إلى `city` واسم العامود `sent` إلى `text`
# </div>

# %%
# QADI data frame
splits = {'train': 'data/train-00000-of-00001.parquet', 'validation': 'data/validation-00000-of-00001.parquet', 'test': 'data/test-00000-of-00001.parquet'}

qadi_train_df = pd.read_parquet("QADI/" + splits["train"])
qadi_validation_df = pd.read_parquet("QADI/" + splits["validation"])
qadi_test_df = pd.read_parquet("QADI/" + splits["test"])

# from QADI source documentation `readme.txt`
county_labeling =['OM', 'SD', 'SA', 'KW', 'QA', 'LB', 'JO', 'SY', 'IQ', 'MA', 'EG', 'PL', 'YE', 'BH', 'DZ', 'AE', 'TN', 'LY']

qadi_train_df.rename(columns={'label': 'country'}, inplace=True)
qadi_validation_df.rename(columns={'label': 'country'}, inplace=True)
qadi_test_df.rename(columns={'label': 'country'}, inplace=True)
 
for i in range(0, len(county_labeling)):
    qadi_train_df['country'].replace([i], county_labeling[i], inplace=True)
    qadi_validation_df['country'].replace([i], county_labeling[i], inplace=True)
    qadi_test_df['country'].replace([i], county_labeling[i], inplace=True)


# %% [markdown]
# <div dir="rtl">
# بعد تحميل مجموعة البيانات `QADI`  ، أولاً قمت بتغيير اسم العامود `label` إلى `country`
# </div>
# 
# <div dir="rtl">
# ومن ثم
# تغيير قيم عامود المناطق `country` من قيم رقمية إلى القيم المذكورة ضمن إرشادات التعامل مع مجموعة البيانات هذه
# </div>

# %%
def data_frame_information(data_frame):
    duplicate_values = data_frame.duplicated()
    total_duplicated = duplicate_values.sum()
    print('total duplication: ', total_duplicated)
    data_frame = data_frame.drop_duplicates()

    total_empty = data_frame.isnull().sum().sum()
    print('total empty cells: ', total_empty)
    data_frame.dropna()
    
    rows = data_frame[:10]
    print('first ten rows', rows)

    print('total examples: ', len(data_frame))
    print('\n')
    
    return data_frame

# %%
madar_train_df = data_frame_information(madar_train_df)
madar_validation_df = data_frame_information(madar_validation_df)
madar_test_df = data_frame_information(madar_test_df)

qadi_train_df = data_frame_information(qadi_train_df)
qadi_validation_df = data_frame_information(qadi_validation_df)
qadi_test_df = data_frame_information(qadi_test_df)

# %% [markdown]
# <div dir="rtl">
# يقوم تابع `data_frame_information` بالبحث عن القيم المكررة وحذفها ومن ثم البحث عن القيم الفارغة وحذفها أيضاً، ومن ثم طباعة أول عشرة عناصر من مجموعة البيانات وأخيراً حساب العدد الكلي للأسطر (أمثلة مجموعة البيانات)
# </div>

# %% [markdown]
# ## [1.2]

# %%
def get_dialect():
    dialect_df = pd.read_excel('dialect_name_unification.xlsx', skiprows=2)

    region = list(dialect_df['English name'])
    country = list(dialect_df['Abbriviation.1'])
    city = list(dialect_df['Abbriviation.2'])
    return city, country, region

city, country, region = get_dialect()

# %% [markdown]
# <div dir="rtl">
# بالاستفادة من الملف المرفق `dialect_name_unification.xlsx` قمت ببناء تابع الـ `get_dialect` الذي يقوم بقراءة الملف المرفق وتحميل انواع المناطق والدول والمدن
# </div>

# %%
def city_paired_region(value):
    if value not in city:
        return np.nan
    index = city.index(value)
    return region[index]

def city_paired_country(value):
    if value not in city:
        return np.nan
    index = city.index(value)
    return country[index]

def country_paired_region(value):
    index = country.index(value)
    return region[index]

# %%
madar_train_df['region'] = madar_train_df['city'].map(city_paired_region)
madar_validation_df['region'] = madar_validation_df['city'].map(city_paired_region)
madar_test_df['region'] = madar_test_df['city'].map(city_paired_region)

madar_train_df["country"] = madar_train_df['city'].map(city_paired_country)
madar_validation_df["country"] = madar_validation_df['city'].map(city_paired_country)
madar_test_df["country"] = madar_test_df['city'].map(city_paired_country)


qadi_train_df['region'] = qadi_train_df['country'].map(country_paired_region)
qadi_validation_df['region'] = qadi_validation_df['country'].map(country_paired_region)
qadi_test_df['region'] = qadi_test_df['country'].map(country_paired_region)
 
qadi_train_df["city"] = np.nan
qadi_validation_df["city"] = np.nan
qadi_test_df["city"] = np.nan

# %% [markdown]
# <div dir="rtl">
# بما يخص مجموعة بيانات `MADAR` تم تشكيل حقل جديد (عامود) لكل من المنطقة `region` والدولة `country` بالاستفادة من قيم حقل المدينة `city`
# </div>
# <div dir="rtl">
# وكذلك الأمر بالنسبة لمجموعة البيانات `QADI` ولكن تم وضع قيم فارغة بحقل المدينة `city`
# </div>

# %% [markdown]
# ## [1.3]

# %%
madar_train_df = madar_train_df.drop(['sentID.BTEC', 'split'], axis=1)
madar_validation_df = madar_validation_df.drop(['sentID.BTEC', 'split'], axis=1)
madar_test_df = madar_test_df.drop(['sentID.BTEC', 'split'], axis=1)

qadi_train_df = qadi_train_df.drop(['id'], axis=1)
qadi_validation_df = qadi_validation_df.drop(['id'], axis=1)
qadi_test_df = qadi_test_df.drop(['id'], axis=1)

# %% [markdown]
# <div dir="rtl">
# قمت هنا بحذف الحقول (الأعمدة) لكل من `sentID.BTEC` و`split` في مجموعة البيانات `MADAR`
# </div>
# <div dir="rtl">
# وحذف الحقل `id` لمجموعة البيانات `QADI`
# </div>

# %%
train_df = pd.concat([madar_train_df, qadi_train_df], ignore_index=True)
validation_df = pd.concat([madar_validation_df, qadi_validation_df], ignore_index=True)
test_df = pd.concat([madar_test_df, qadi_test_df], ignore_index=True)

# %% [markdown]
# <div dir="rtl">
# تم الدمج بسلام وأمان
# </div>

# %%
train_df.to_csv('train_data.csv', index=False)
validation_df.to_csv('validation_data.csv', index=False)
test_df.to_csv('test_data.csv', index=False)

# %% [markdown]
# <div dir="rtl">
# قمت هنا بتخزين المجموعات على جهازي لسهولة استدعائها لاحقاً وقد ساعدتني هذه الخطوة بتوفير الوقت اللازم لتحميل المجموعات من البداية ومعالجتها وبالتالي التركيز على تحقيق محتوى الطلبات التالية
# </div>

# %% [markdown]
# # مهمة 02 : فهم وتحليل البيانات
# 
# EDA

# %%
# load data
data = pd.read_csv('train_data.csv', low_memory=False)

# %% [markdown]
# ## [2.1]
# 

# %%
region_counts = data['region'].value_counts()
country_counts = data['country'].value_counts()
city_counts = data['city'].dropna().value_counts()

# %%
# plot pie charts
fig, axes = plt.subplots(1, 3, figsize=(16, 9))

region_counts.plot.pie(ax=axes[0], autopct='%1.1f%%', title='Distribution by Region')
country_counts.plot.pie(ax=axes[1], autopct='%1.1f%%', title='Distribution by Country')
city_counts.plot.pie(ax=axes[2], autopct='%1.1f%%', title='Distribution by City')

plt.tight_layout()
plt.show()

# %% [markdown]
# <div dir="rtl">
# نلاحظ انحياز بيانات المناطق `region` لصالح: (GULF, LEVANT, MAGHREB)
# </div>
# 
# <div dir="rtl">
# وانحياو في بيانات المدن `city` لصالح: (RAB, BEI, DOH...)
# </div>

# %% [markdown]
# ## [2.2]

# %%
for i in range(0, 5):
    print('original phrase: ',data['text'][i])
    print('after preprocessing: ', nltk.word_tokenize(data['text'][i]))
    print('\n')

# %%
arabic_text_path = "arabic_text.txt"
loaded_arabic_text = None

if os.path.exists(arabic_text_path):
    with open("arabic_text.txt", "r", encoding="utf-8") as file:
        loaded_arabic_text = file.read()

else:
    text = " ".join(data['text'].astype(str))
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)
    loaded_arabic_text = arabic_reshaper.reshape(text) 

    with open("arabic_text.txt", "w", encoding="utf-8") as file:
        file.write(loaded_arabic_text)
        

# %% [markdown]
# <div dir="rtl">
# تحويل البيانات إلى نص لتسهيل استخراج الكلمات (tokenize)
# </div>
# 
# <div dir="rtl">
# وهنا قمت بتخزين الخرج على جهازي لان عملية تحويل نصف مليون عنصر إلى نص `.txt` عملية مكلفة زمنياً فبذلك استغنيت عن الحاجة لإعادة تشغيل هذه العملية بالطلبات القادمة وأصبحت اقرأ الملف `arabic_text.txt`
# </div>

# %%
data_tokenized = nltk.word_tokenize(loaded_arabic_text)
frequencies = Counter(data_tokenized)

print('total vocab: ', len(data_tokenized))
print('total unique vocab: ', len(frequencies))

# %% [markdown]
# <div dir="rtl">
# استخدمت التابع `Counter` عن سواه وليس توابع الـ `dictionary` لأنني احتاج لمعرفة أكثر الكلمات تكراراً فيما بعد وأقلها تكراراً
# </div>

# %% [markdown]
# ## [2.3]

# %%
bidi_text_path = "bidi_text.txt"
loaded_bidi_text = None

if os.path.exists(bidi_text_path):
    with open("bidi_text.txt", "r", encoding="utf-8") as file:
        loaded_bidi_text = file.read()

else:
    loaded_bidi_text = get_display(loaded_arabic_text)  # Correct text direction for Arabic

    with open("bidi_text.txt", "w", encoding="utf-8") as file:
        file.write(loaded_bidi_text)

# %% [markdown]
# <div dir="rtl">
# بعد أن حاولت مباشرةً طباعة الـ `word cloud` واجهة مشكلة أن الكلمات تظهر مكتوبةً من اليسار إلى اليمين وليس من اليمين إلى اليسار كما نعهدها باللغة العربية وبالتالي فهي غير مفهومة.
# لذلك استخدمت مكتبة `bidi.algorithm` لعرضها بالشكل الصحيح ولكنها عملية مكلفة زمنياً فقمت بتخزين الخرج على جهازي لسهولة استدعائه
# </div>

# %%
# plot word cloud
wordcloud = WordCloud(font_path='arial', width=800, height=400, background_color='white').generate(loaded_bidi_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud for Arabic Sentences", fontsize=16)
plt.show()

# %% [markdown]
# <div dir="rtl">
# نلاحظ أن أكثر الكلمات شيوعاً هي كلمات مشتركة بين جميع اللهجات وليست منحازة للهجة بذاتها
# </div>

# %% [markdown]
# ## [2.4]

# %%
def tokenized_text_information(main_script, n):
    preprocessed_script = " ".join(main_script.astype(str))
    preprocessed_script = re.sub(r'[^\u0600-\u06FF\s]', '', preprocessed_script)

    words = preprocessed_script.split() 
    pairs = list(bigrams(words)) 
    triples = list(trigrams(words))
    

    preprocessed_words = nltk.word_tokenize(preprocessed_script)
    preprocessed_words = [word for word in preprocessed_words if word not in stopwords_arabic]
    
    collocations_bigram = list(bigrams(preprocessed_words)) 
    collocations_trigam = list(trigrams(preprocessed_words))
    
    counter = Counter(words) 
    pair_counter = Counter(pairs) 
    triple_counter = Counter(triples) 
    
    collocations_bigram_counter = Counter(collocations_bigram) 
    collocations_trigram_counter = Counter(collocations_trigam) 
    
    most_occur = counter.most_common(n) 
    most_rare = [element for element in counter if counter[element] == 1][: n]
    
    pair_most_occur = pair_counter.most_common(n) 
    triple_most_occur = triple_counter.most_common(n) 
    
    collocations_bigram_most_occur = collocations_bigram_counter.most_common(n) 
    collocations_trigram_most_occur = collocations_trigram_counter.most_common(n) 
    
    return most_occur, most_rare, pair_most_occur, triple_most_occur, collocations_bigram_most_occur, collocations_trigram_most_occur

# %%
script = data['text'][:10000]
n = 10
most_occur, most_rare, pair_most_occur, triple_most_occur, collocations_bigram_most_occur, collocations_trigram_most_occur = tokenized_text_information(script, 10)

print(f'most {n} occurred words: ', most_occur)
print(f'most {n} rare words: ', most_rare)
print(f'most {n} occurred paired: ', pair_most_occur)
print(f'most {n} occurred triples: ', triple_most_occur)
print(f'most {n} occurred collocations bigram: ', collocations_bigram_most_occur)
print(f'most {n} occurred collocations trigram: ', collocations_trigram_most_occur)

# %% [markdown]
# <div dir="rtl">
# قمت بتجريد النص من الكلمات غير المهمة مثل (أنا، من، على، أنت...) لاستخراج الكلمات المهمة فنلاحظ أن الكلمات المهمة قد انحازت للهجة معينة أما الكلمات الأكثر تكراراً فهي مشتركة بين كل اللهجات
# </div>

# %% [markdown]
# ## [2.5]

# %%
def most_common_words(label, data ,threshold):
    
    texts_clean = []
    for text in data:
        text = re.sub(r'\$\w*', '', str(text))
        text = re.sub(r'\d+','',text)
        text = re.sub(r'[^\w\s]','', text) 
        text = re.sub(r'https?:\/\/.*[\r\n]*', '', text)
        text = re.sub(r'^RT[\s]+', '', text)
        text = re.sub(r'[^\u0600-\u06FF\s]', '', text)
        text = re.sub(r'#', '', text)
        text = text.strip()
        text_tokens = [text][0].split()

        for word in text_tokens:
            if (word not in stopwords_arabic and word not in string.punctuation):
                texts_clean.append(word)

    counter = Counter(texts_clean) 
    frequent_words = {word: count for word, count in counter.items() if count > threshold}

    return frequent_words

# %% [markdown]
# <div dir="rtl">
# تابع يقوم بعملية تنظيف للنص ويحسب أكثر الكلمات تكراراً بعد أن يتجاوز تكرارها عتبة يزودنا بها المستخدم
# </div>

# %% [markdown]
# <div dir="rtl">
# 
# </div>

# %%
levant_region = data[data['region'] == 'Levant'].get('text')
levant_tokens = Counter(levant_region)

rest_of_the_region = data[data['region'] != 'Levant'].get('text')
rest_of_the_region_tokens = Counter(rest_of_the_region)

unique_levant_words = set(rest_of_the_region_tokens.keys()) - set(levant_tokens.keys())
print('Levant-Region most common words: ', unique_levant_words)


# %% [markdown]
# <div dir="rtl">
# نلاحظ تشابه كبير بين مفردات اللهجة
# </div>

# %% [markdown]
# ## [2.6]

# %%
def get_similarity(column_name):
    data["text"] = data["text"].fillna("").astype(str)
    
    text = data.groupby(column_name)["text"].apply(lambda x: " ".join(x)).reset_index()

    regions = text[column_name].apply(lambda x: get_display(arabic_reshaper.reshape(x))).tolist()
    texts = text["text"].tolist()
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(texts)

    similarity_matrix = cosine_similarity(tfidf_matrix)
    similarity_df = pd.DataFrame(similarity_matrix, index=regions, columns=regions)
    
    return similarity_df

# %% [markdown]
# <div dir="rtl">
# تابع الـ `get_similarity` هو تابع مساعد لرسم الـ `heat map` يقوم بحساب التشابه بين كل لهجة واللهجات الباقية
# </div>

# %%
# for regions
sns.heatmap(get_similarity('region'), annot=True, cmap="YlGnBu", cbar=True, fmt=".2f")

plt.title('HeatMap for Region Similarity')
plt.ylabel("Region")
plt.xlabel("Region")

plt.tight_layout()
plt.show()


# %%
# for countries
sns.heatmap(get_similarity('country'), annot=True, cmap="YlGnBu", cbar=True, fmt=".2f")

plt.title('HeatMap for Country Similarity')
plt.ylabel("Country")
plt.xlabel("Country")

plt.show()


# %%
# for cities
sns.heatmap(get_similarity('city'), annot=True, cmap="YlGnBu", cbar=True, fmt=".2f")

plt.title('HeatMap for City Similarity')
plt.ylabel("City")
plt.xlabel("City")
plt.show()

# %% [markdown]
# <div dir="rtl">
# هنالك تشابه كبير حيث يتجاوز الـ 70 بالمائة بين جميع اللهجات عندما يتعلق الأمر بالمنطقة أما بالنسبة لهذا التشابه فهو يقل على مستوى الدولة ليصبح قليل جداً على مستوى المدينة
# </div>

# %% [markdown]
# ## [2.7]

# %%
fasttext_embeddings_path = "cc.ar.300.vec"  

try:
    print("Loading FastText vectors. This may take a while...")
    model_fasttext = gensim.models.KeyedVectors.load_word2vec_format(fasttext_embeddings_path, binary=False)
    print("FastText vectors loaded successfully.")
except FileNotFoundError:
    print("Error: Pre-trained FastText file not found. Ensure 'cc.ar.300.vec' is in the working directory.")
    raise

data = combined_train_df['text'].tolist()

oov_count = 0
total_words = 0

for sentence in data:
    words = sentence.split()  
    total_words += len(words)  
    
    for word in words:
        if word not in model_fasttext.key_to_index: 
            oov_count += 1

# Calculate OOV percentage
oov_percentage = (oov_count / total_words) * 100

# Step 4: Print the results
print(f"Total Words: {total_words}")
print(f"OOV Words: {oov_count}")
print(f"OOV Percentage: {oov_percentage:.2f}%")

# %%
# word2vec

from gensim.models import Word2Vec

word2vec_model_path = "w2v_SG_300_3_400_10.model"

print("Loading Word2Vec model. This may take a while...")
word2vec_model = Word2Vec.load(word2vec_model_path)
print("Word2Vec model loaded successfully.")

data = combined_train_df['text'].tolist()

oov_count = 0
total_words = 0

for sentence in data:
    words = sentence.split()
    total_words += len(words) 
    
    for word in words:
        if word not in word2vec_model.wv.key_to_index: 
            oov_count += 1

oov_percentage = (oov_count / total_words) * 100

# Print results
print(f"Total Words: {total_words}")
print(f"OOV Words: {oov_count}")
print(f"OOV Percentage: {oov_percentage:.2f}%")

# %%
# glove

glove_embeddings_path = "vectors.txt" 

glove_embeddings = {}

print("Loading GloVe vectors. This may take a while...")
with open(glove_embeddings_path, 'rt', encoding='utf-8') as f:
    for line in f:
        values = line.rstrip().split(' ')
        word = values[0]  # The word
        vector = np.asarray(values[1:], dtype='float32')  
        glove_embeddings[word] = vector

print(f"GloVe vectors loaded successfully. Loaded {len(glove_embeddings)} word vectors.")

data = combined_train_df['text'].tolist()

oov_count = 0
total_words = 0

for sentence in data:
    words = sentence.split()  
    total_words += len(words) 

    for word in words:
        if word not in glove_embeddings:  
            oov_count += 1

oov_percentage = (oov_count / total_words) * 100

print(f"Total Words: {total_words}")
print(f"OOV Words: {oov_count}")
print(f"OOV Percentage: {oov_percentage:.2f}%")

# %% [markdown]
# <div dir="rtl">
# نلاحظ تفوق نموذج `fasttext`
# </div>

# %% [markdown]
# # مهمة 03 : تنظيف وتوحيد النص
# 
# normalization and cleaning Text

# %% [markdown]
# ## [3.1]
# 

# %%

# حذف المحارف غير العربية
def remove_english_letters(text):
    return re.sub(r'[^\u0600-\u06FF\s]', '', text)

# حذف الأرقام
def remove_numbers(text):
    return re.sub(r'\d+', '', text)

# استقصاء اشارات الوقف والتعجب ومحارف قد ترد في التغريدات العربية
def remove_special_characters(text):
    text = re.sub(r'\$\w*', '', str(text))
    text = re.sub(r'[^\w\s]','', text) 
    text = re.sub(r'https?:\/\/.*[\r\n]*', '', text)
    text = re.sub(r'^RT[\s]+', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'#', '', text)
    text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()
    return text

# استقصاء الكلمات غير المهمة مثل (أنا، أنت، من، إلى...)
def remove_stop_words(doc):
    doc = doc.split()
    return [word for word in doc if word not in stopwords_arabic]

# استقصاء الكلمات غير المهمة مثل (أنا، أنت، من، إلى...)
def remove_stop_words_without_split(doc):
    return [word for word in doc if word not in stopwords_arabic]

# العثور على جذر الكلمة
def get_stem(doc):
    return [stemmer.stem(word) for word in doc]

# عملية استخراج مفردات النص
def get_tokens(text):
    return word_tokenize(text)

# استقصاء التشكيل
def remove_diacritics(text):
    arabic_diacritics = re.compile("     ّ    |    َ    |    ً    |    ُ    |    ٌ    |    ِ    |    ٍ    |    ْ    |    ـ    ", re.VERBOSE)
    text = re.sub(arabic_diacritics, '', text)
    return text

# توحيد الأحرف التي قد ترد مع همزات
def normalize_arabic(text):
    text = re.sub("[٩٨٧٦٥٤٣٢١٠]", "", text)
    text = re.sub("[ٱإأآاﺂ]", "ا", text)
    text = re.sub("[ﺂ]", "ﺎ", text)
    text = re.sub("[ﻷ]", "ﻻ", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("[ۇۈۆۉ]", "و", text)
    text = re.sub("[ﮩئ]", "ي", text)
    text = re.sub("ة", "ه", text)
    text = re.sub("[گڳ]", "ک", text)
    text = re.sub("[ڤ]", "ف", text)
    text = re.sub("[چ]", "ج", text)
    text = re.sub("[_]", " ", text)
    return text    

# %% [markdown]
# ## [3.2]

# %%
def preprocess_data(text, functions):
    if type(text) != str:
        text = " ".join(text)
    for function in functions:
        if type(text) == str and (function == remove_stop_words or function == get_stem):
            text = text.split()
        
        text = function(text)
    
    if type(text) == str:
        text = text.split()
    
    return text

# %% [markdown]
# ## [3.3]

# %%
before_cleaning_data_tokenized = loaded_arabic_text.split()
before_cleaning_frequencies = Counter(before_cleaning_data_tokenized)

print('total vocab before cleaning: ', len(before_cleaning_data_tokenized))
print('total unique vocab before cleaning: ', len(before_cleaning_frequencies))

data["text"] = data["text"].fillna("").astype(str)
data_text = list(data.get('text'))
functions = [remove_special_characters, remove_numbers, remove_english_letters, remove_diacritics, normalize_arabic, get_tokens, remove_stop_words_without_split]
data_tokenized = preprocess_data(data_text, functions)
frequencies = Counter(data_tokenized)

print('total vocab after cleaning: ', len(data_tokenized))
print('total unique vocab after cleaning: ', len(frequencies))

# %% [markdown]
# <div dir="rtl">
# نلاحظ أن نسبة لا بأس فيها من الكلمات قد تم حذفها لعدم أهميتها في تمييز اللهجة أو نوعية النص
# </div>

# %% [markdown]
# ## [3.4]

# %%
def preprocess_single_text(text):
    functions = [remove_special_characters, remove_numbers, remove_english_letters, remove_diacritics, normalize_arabic, get_tokens, remove_stop_words_without_split]
    data_tokenized = preprocess_data(str(text), functions)
    
    cleaned_text = " ".join(data_tokenized)
    
    return cleaned_text

# %%
data['cleaned_text'] = data['text'].map(preprocess_single_text)
mask = data['cleaned_text'].str.len() > 5
edited_data = data[mask].copy()

print('lines that have less then 5 characters is: ', (len(data) - len(edited_data)))

# %% [markdown]
# # مهمة 04  : بناء النموذج المرجعي
# 
# Model Baseline

# %% [markdown]
# ## [4.1]
# 

# %%
def load_data(dataset, y_type):
    data = pd.read_csv(f'{dataset}_data.csv', low_memory=False)
    data["text"] = data["text"].fillna("").astype(str)
    data[y_type] = data[y_type].fillna("").astype(str)
    x = list(data.get('text'))
    y = list(data.get(y_type))
    return x, y

# %% [markdown]
# 

# %%
# load data
x_train, y_train = load_data('train', 'region')
x_validation, y_validation = load_data('validation', 'region')
x_test, y_test = load_data('test', 'region')

# %% [markdown]
# <div dir="rtl">
# إيجاد مجموعة الدخل `x` ومجموعة الخرج `y` باستخدام التابع المساعد `load_data` الذي يقرأ مجموعة البيانات التي خزنتها سابقاً على جهازي
# </div>

# %% [markdown]
# ## [4.2]

# %%
def multinomial_naive_bayes(x, y, preprocess_functions, f1_score_average=None):
    x_preprocessed = [" ".join(preprocess_data([element], preprocess_functions)) for element in x]

    tfidf = TfidfVectorizer()
    x_vectorized = tfidf.fit_transform(x_preprocessed)
    
    mnb = MultinomialNB(alpha=0.8, fit_prior=True, force_alpha=True)
    mnb.fit(x_vectorized, y)
    
    y_prediction = mnb.predict(x_vectorized)
    accuracy_mnb = accuracy_score(y, y_prediction)
    balanced_accuracy_mnb = balanced_accuracy_score(y, y_prediction)
    
    # [None, 'micro', 'macro', 'weighted']
    f1_mnb = f1_score(y, y_prediction, average=f1_score_average)
    return accuracy_mnb, balanced_accuracy_mnb, f1_mnb


# %%
accuracy_mnb, balanced_accuracy_mnb, f1_mnb = multinomial_naive_bayes(x_train, y_train, [], 'weighted')

print('Multinomial Naive Bayes - Accuracy: ', accuracy_mnb)
print('Multinomial Naive Bayes - Balanced Accuracy: ', balanced_accuracy_mnb)
print('Multinomial Naive Bayes - F1-score for region class: ', f1_mnb)

# %% [markdown]
# <div dir="rtl">
# تدريب بدون تنظيف للبيانات
# </div>

# %% [markdown]
# ## [4.3]

# %%
# save cache
comparison_table['question_step_number'].append("4.2")
comparison_table['model_name'].append('multinomial_naive_bayes')
comparison_table['features'].append('list of words')
comparison_table['model_parameters'].append('(x, y, f1_score_average=None)')
comparison_table['preprocessing_methods'].append("None")
comparison_table['accuracy'].append(accuracy_mnb)
comparison_table['balance_accuracy'].append(balanced_accuracy_mnb)
comparison_table['f1_score'].append(f1_mnb)

# %% [markdown]
# ## [4.4]

# %%
# remove english letters
functions = [remove_english_letters]
accuracy_mnb_without_english_letter, balanced_accuracy_mnb_without_english_letter, f1_mnb_without_english_letter = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_without_english_letter)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_without_english_letter)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_without_english_letter)

# %% [markdown]
# <div dir="rtl">
# حذف الحروف الانكليزية وتدريب البيانات
# </div>

# %%
# remove numbers
functions = [remove_numbers]
accuracy_mnb_without_number, balanced_accuracy_mnb_without_number, f1_mnb_without_number = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_without_number)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_without_number)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_without_number)

# %% [markdown]
# <div dir="rtl">
# حذف الأرقام وتدريب البيانات
# </div>

# %%
# remove special characters
functions = [remove_special_characters]
accuracy_mnb_without_special_characters, balanced_accuracy_mnb_without_special_characters, f1_mnb_without_special_characters = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_without_special_characters)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_without_special_characters)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_without_special_characters)

# %% [markdown]
# <div dir="rtl">
# حذف المحارف المميزة والتي قد ترد في التغريدات العربية ومن ثم تدريب البيانات
# </div>

# %%
# remove stop words
functions = [get_tokens, remove_stop_words_without_split]
accuracy_mnb_without_stop_words, balanced_accuracy_mnb_without_stop_words, f1_mnb_without_stop_words = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_without_stop_words)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_without_stop_words)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_without_stop_words)

# %% [markdown]
# <div dir="rtl">
# حذف الكلمات غير المهمة مثل (أنا، أنت، على، إلى..) ومن ثم تدريب البيانات
# </div>

# %%
# ge tokens
functions = [get_tokens]
accuracy_mnb_tokens, balanced_accuracy_mnb_tokens, f1_mnb_tokens = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_tokens)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_tokens)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_tokens)

# %% [markdown]
# <div dir="rtl">
# بدل من معالجة نصوص معالجة مفردات
# </div>

# %%
# remove diacritics
functions = [remove_diacritics]
accuracy_mnb_without_diacritics, balanced_accuracy_mnb_without_diacritics, f1_mnb_without_diacritics = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_without_diacritics)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_without_diacritics)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_without_diacritics)

# %% [markdown]
# <div dir="rtl">
# حذف التشكيل من ثم التدريب
# </div>

# %%
# normalize arabic
functions = [normalize_arabic]
accuracy_mnb_with_normalization, balanced_accuracy_mnb_with_normalization, f1_mnb_with_normalization = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_with_normalization)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_with_normalization)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_with_normalization)

# %% [markdown]
# <div dir="rtl">
# توحيد الأحرف وحذف الأرقام العربية ومن ثم التدريب
# </div>

# %%
# with stemming
functions = [get_stem]
accuracy_mnb_with_stemming, balanced_accuracy_mnb_with_stemming, f1_mnb_with_stemming = multinomial_naive_bayes(x_train, y_train, functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_with_stemming)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_with_stemming)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_with_stemming)

# %% [markdown]
# <div dir="rtl">
# إيجاد جذر الكلمات في مجموعة البيانات من ثم التدريب
# </div>

# %% [markdown]
# <div dir="rtl">
# بالنسبة لي أرى أن من أكثر العمليات المفيدة منطقياً وكما ظهر معنا من خلال التجريب هي عملية حذف المحارف المميزة التي قد ترد في التغريدات العربية وحذف الكلمات غير المهمة مثل ضمائر المتكلم وأحرف الجر وأخيراً وليس آخراً عملية توحيد النص التي أراها مفيدة جداً ومهمة.
# أما من أسوء العمليات والتي أثرت سلباً على دقة التصنيف هي إيجاد جذر الكلمات والتي جعلت من النصوص متشابهة تماماً بدون أي تمييز في تنوع كتابة الكلمات وفقاً للهجة
# </div>

# %% [markdown]
# ## [4.5]

# %%
# the best function
best_functions = [remove_numbers, remove_special_characters, remove_diacritics, get_tokens, remove_stop_words_without_split]

# %%
# with the best preprocessing
accuracy_mnb_with_preprocessing, balanced_accuracy_mnb_with_preprocessing, f1_mnb_with_preprocessing = multinomial_naive_bayes(x_train, y_train, best_functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_with_preprocessing)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_with_preprocessing)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_with_preprocessing)

# %%
# save cache
comparison_table['question_step_number'].append("4.5")
comparison_table['model_name'].append('multinomial_naive_bayes')
comparison_table['features'].append('list of words')
comparison_table['model_parameters'].append('(x_train, y_train, [remove_special_characters, remove_stop_words], weighted)')
comparison_table['preprocessing_methods'].append("remove number, special characters, diacritics and stop words")
comparison_table['accuracy'].append(accuracy_mnb_with_preprocessing)
comparison_table['balance_accuracy'].append(balanced_accuracy_mnb_with_preprocessing)
comparison_table['f1_score'].append(f1_mnb_with_preprocessing)

# %%
compare_values = {
    'Label': ['without preprocessing', 'remove english letters', 'remove numbers', 'remove special characters', 'remove stop words', 'with stemming', 'tokenize', 'remove diacritics', 'normalize arabic', 'with the best preprocessing'],
    'Accuracy': [accuracy_mnb, accuracy_mnb_without_english_letter, accuracy_mnb_without_number, accuracy_mnb_without_special_characters, accuracy_mnb_without_stop_words, accuracy_mnb_with_stemming, accuracy_mnb_tokens, accuracy_mnb_without_diacritics, accuracy_mnb_with_normalization, accuracy_mnb_with_preprocessing],
    'Balanced Accuracy': [balanced_accuracy_mnb, balanced_accuracy_mnb_without_english_letter, balanced_accuracy_mnb_without_number, balanced_accuracy_mnb_without_special_characters, balanced_accuracy_mnb_without_stop_words, balanced_accuracy_mnb_with_stemming, balanced_accuracy_mnb_tokens, balanced_accuracy_mnb_without_diacritics, balanced_accuracy_mnb_with_normalization, balanced_accuracy_mnb_with_preprocessing],
    'F1 Score': [f1_mnb, f1_mnb_without_english_letter, f1_mnb_without_number, f1_mnb_without_special_characters, f1_mnb_without_stop_words, f1_mnb_with_stemming, f1_mnb_tokens, f1_mnb_without_diacritics, f1_mnb_with_normalization, f1_mnb_with_preprocessing]
}

table = pd.DataFrame(compare_values)
table

# %% [markdown]
# ## [4.6]

# %%
def multinomial_naive_bayes_with_adjusted_tfidf(x, y, preprocess_functions, f1_score_average=None):
    x_preprocessed = [" ".join(preprocess_data([element], best_functions)) for element in x] 
    tfidf = TfidfVectorizer(
    input='content',
    encoding='utf-8',
    decode_error='strict',
    strip_accents='unicode',
    lowercase=False,
    analyzer='word',
    max_df=0.3,
    min_df=5,
    max_features=10000,
    binary=False,
    dtype=np.float32
    )

    x_vectorized = tfidf.fit_transform(x_preprocessed)

    mnb = MultinomialNB(alpha=0.05, fit_prior=True, force_alpha=True)
    mnb.fit(x_vectorized, y)
    
    y_prediction = mnb.predict(x_vectorized)
    accuracy_mnb = accuracy_score(y, y_prediction)
    balanced_accuracy_mnb = balanced_accuracy_score(y, y_prediction)
    
    # [None, 'micro', 'macro', 'weighted']
    f1_mnb = f1_score(y, y_prediction, average=f1_score_average)
    return accuracy_mnb, balanced_accuracy_mnb, f1_mnb


# %%
accuracy_mnb_with_tfidf_adjustment, balanced_accuracy_mnb_with_tfidf_adjustment, f1_mnb_with_tfidf_adjustment = multinomial_naive_bayes_with_adjusted_tfidf(x_train, y_train, best_functions, 'weighted')

print('Multinomial Naive Bayes With Preprocessing - Accuracy: ', accuracy_mnb_with_tfidf_adjustment)
print('Multinomial Naive Bayes With Preprocessing - Balanced Accuracy: ', balanced_accuracy_mnb_with_tfidf_adjustment)
print('Multinomial Naive Bayes With Preprocessing - F1-score for region class: ', f1_mnb_with_tfidf_adjustment)

# %%
compare_values['Label'].append('with TF-IDF improvement')
compare_values['Accuracy'].append(accuracy_mnb_with_tfidf_adjustment)
compare_values['Balanced Accuracy'].append(balanced_accuracy_mnb_with_tfidf_adjustment)
compare_values['F1 Score'].append(f1_mnb_with_tfidf_adjustment)
table = pd.DataFrame(compare_values)
table

# %% [markdown]
# <div dir="rtl">
# نلاحظ تفوق النموذج الذي يحمل اسم `with the best preprossing` حيث استخدم فيه التوابع الآتية :
# </div>
# <div dir="rtl">
# حذف الأرقام، حذف اشارات التوقف والتعجب ومحارف غير عربية قد ترد في التغريدات، حذف التشكيل، استخراج الكلمات وحذف منها الكلمات غير المهمة
# </div>

# %% [markdown]
# # مهمة 05 : التدريب باستخدام نماذج التعلم العميق
# 
# Deep learning

# %%
# model_fully_connected = keras.saving.load_model("model_fully_connected.keras")
# model_no_editing = keras.saving.load_model("model_no_editing.keras")
# model_frozen = keras.saving.load_model("model_frozen.keras")
model_trainable = keras.saving.load_model("model_trainable.keras")

# history_fully_connected = json.load(open('history_fully_connected', 'r'))
# history_no_editing = json.load(open('history_no_editing', 'r'))
# history_frozen = json.load(open('history_frozen', 'r'))
# history_trainable = json.load(open('history_trainable', 'r'))

# %% [markdown]
# <div dir="rtl">
# ينصح بالاطلاع على هذه الخلية عند الانتهاء من دراسة الطلب لأنها تقوم باستدعاء ما تم انجازه خلال الطلب وقمت بتخزين الخرج على جهازي لتجنب تدريب النماذج في كل مرة من أجل تسريع سير العمل
# </div>

# %% [markdown]
# ## [5.1]

# %%
def custom_preprocessor(text):
    text = str(text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\$\w*', '', text)
    text = re.sub(r'[^\w\s]','', text) 
    text = re.sub(r'https?:\/\/.*[\r\n]*', '', text)
    text = re.sub(r'^RT[\s]+', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)
    arabic_diacritics = re.compile("     ّ    |    َ    |    ً    |    ُ    |    ٌ    |    ِ    |    ٍ    |    ْ    |    ـ    ", re.VERBOSE)
    text = re.sub(arabic_diacritics, '', text)
    text = normalize_arabic(text)
    text.translate(str.maketrans('', '', string.punctuation))
    text = word_tokenize(text)
    sentence = [word for word in text if word not in stopwords_arabic]
    text = " ".join(sentence)
    return text

# %% [markdown]
# <div dir="rtl">
# تابع مساعد لعملية تنظيف البيانات للطلب الخامس ووضعت فيه أفضل العمليات التي وجدتها من الطلب السابق
# </div>

# %%
x_train_tokens = [gensim.utils.simple_preprocess(custom_preprocessor(text)) for text in x_train]
x_validation_tokens = [gensim.utils.simple_preprocess(custom_preprocessor(text)) for text in x_validation]
x_test_tokens = [gensim.utils.simple_preprocess(custom_preprocessor(text)) for text in x_test]

dictionary = Dictionary(x_train_tokens)

x_train_corpus = [dictionary.doc2bow(text) for text in x_train_tokens]
x_validation_corpus = [dictionary.doc2bow(text) for text in x_validation_tokens]
x_test_corpus = [dictionary.doc2bow(text) for text in x_test_tokens]

tfidf_model = TfidfModel(x_train_corpus)
x_train_tfidf = tfidf_model[x_train_corpus]
x_validation_tfidf = tfidf_model[x_validation_corpus]
x_test_tfidf = tfidf_model[x_test_corpus]

x_train_vectorized = gensim.matutils.corpus2csc(x_train_tfidf).T
x_validation_vectorized = gensim.matutils.corpus2csc(x_validation_tfidf).T
x_test_vectorized = gensim.matutils.corpus2csc(x_test_tfidf).T


# %%

label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_validation_encoded = label_encoder.transform(y_validation)
y_test_encoded = label_encoder.transform(y_test)
    

# %%
print(x_test_tokens[0])
print(x_test_corpus[0])
print(x_test_tfidf[0])
print(x_test_vectorized[0])

# %% [markdown]
# <div dir="rtl">
# لقد عانيت هنا كثيراً في عملية إيجاد شعاع يمثل كل كلمة والمشاكل التي تطرقت لحلها هي مشاكل في تجاوز الحد اللازم لاستهلاك الذاكرة عند التدريب فقمت باستخدام `gensim` وهي مكتبة مفيدة جداً لهذه الحالات ومتطورة عن `sklearn` ومخصصة للتعامل مع البيانات الضخمة
# </div>
# 
# <div dir="rtl">
# ومن ثم قمت بتحويل مجموعة بيانات الخرج `y` لـ `label encoder` لضرورة هذه الخطوة في عملية تدريب النماذج التالية
# </div>

# %%
def batch_generator(x, y, batch_size):
    num_samples = x.shape[0]
    while True:
        for offset in range(0, num_samples, batch_size):
            end = min(offset + batch_size, num_samples)
            x_batch = x[offset:end]
            y_batch = y[offset:end]
            
            x_batch = tf.sparse.SparseTensor(
                indices=np.vstack((x_batch.nonzero()[0], x_batch.nonzero()[1])).T,
                values=x_batch.data,
                dense_shape=x_batch.shape
            )
            
            yield x_batch, y_batch

batch_size = 32768
initial_learning_rate = 0.01
learning_rate = ExponentialDecay( initial_learning_rate=initial_learning_rate, decay_steps=100000, decay_rate=0.96, staircase=True)
input_dim = x_train_vectorized.shape[1]

# %% [markdown]
# <div dir="rtl">
# بعد محاولات فاشلة بتدريب مجموعة البيانات مباشرةً وجدت أن من الأفضل استخدام عملية الـ `batching` لتسريع أداء التدريب.
# واستخدمت `learning rate decay` لتحسين التعلم
# </div>
# 
# <div dir="rtl">
# وقمت هنا ببناء تابع الـ `batch_generator` لأن الـ `batches`  التي يتم استخدامها مباشرة من قبل النموذج بطيئة جداً وبهذا تم ضمان سرعة  تنفيذ النموذج
# </div>

# %%
model_fully_connected = Sequential()
model_fully_connected.add(Dense(128, activation='relu', input_dim=input_dim))
model_fully_connected.add(Dense(64, activation='relu'))
model_fully_connected.add(Dense(len(set(y_train_encoded)), activation='softmax'))

model_fully_connected.compile(optimizer=Adam(learning_rate=learning_rate), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

steps_per_epoch = x_train_vectorized.shape[0] // batch_size
validation_steps = x_validation_vectorized.shape[0] // batch_size

history_fully_connected = model_fully_connected.fit(
    batch_generator(x_train_vectorized, y_train_encoded, batch_size),
    validation_data=batch_generator(x_validation_vectorized, y_validation_encoded, batch_size),
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    epochs=10
)


# %% [markdown]
#   <!-- remove -->
#   صار اوفر فيت لانو الباتش صغيرة ما تعلم ولما كبرتا وضفت ريغيو صارت اللوس كثير كبيرة وبالتالي تعلم بطيء وعدم فهم

# %%
loss_fully_connected, accuracy_fully_connected = model_fully_connected.evaluate(
    batch_generator(x_test_vectorized, y_test_encoded, batch_size),
    steps=validation_steps
)
print(f"Validation Loss: {loss_fully_connected}, Validation Accuracy: {accuracy_fully_connected}")


# %% [markdown]
# <div dir="rtl">
# تقوم هذه الخلية بقياس مدى فعالية النموذج على مجموعة بيانات الاختبار `test`
# </div>

# %%
def f1_score_cal(y_true, y_pred):
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')

    return f1_score(y_true, y_pred, average='weighted')

# %% [markdown]
# <div dir="rtl">
# خوارزمية لتقوم بحساب الـ 'f1_score` ووضعتها في تابع لسهولة استدعائها لاحقاً
# </div>

# %%
y_train_prediction_fully_connected = model_fully_connected.predict(x_train_vectorized)
y_train_prediction_fully_connected = np.round(y_train_prediction_fully_connected).astype(int)
y_train_prediction_fully_connected = [np.argmax(arr) for arr in y_train_prediction_fully_connected]

y_validation_prediction_fully_connected = model_fully_connected.predict(x_validation_vectorized)
y_validation_prediction_fully_connected = np.round(y_validation_prediction_fully_connected).astype(int)
y_validation_prediction_fully_connected = [np.argmax(arr) for arr in y_validation_prediction_fully_connected]

# %% [markdown]
# <div dir="rtl">
# هنا قمت بعملية `normalization` لشعاع الخرج المتوقع من النموذج ليشابه شكل شعاع الخرج لمجموعة البيانات الأساسية الصحيحة
# </div>

# %%
balanced_accuracy_fully_connected = balanced_accuracy_score(y_validation_encoded, y_validation_prediction_fully_connected)
f1_score_fully_connected = f1_score_cal(y_train_encoded, y_train_prediction_fully_connected)

# %% [markdown]
# <div dir="rtl">
# حساب كل من الـ `balance accuracy` والـ `f1_score` وهذا ما سيتم تكراره بجميع النماذج التالية
# </div>

# %%
# save cache
comparison_table['question_step_number'].append("5.1")
comparison_table['model_name'].append('fully connected layer model')
comparison_table['features'].append('vector of word')
comparison_table['model_parameters'].append('(optimizer=Adam(learning_rate=learning_rate), loss=\'sparse_categorical_crossentropy\', metrics=[\'accuracy\'])')
comparison_table['preprocessing_methods'].append('remove number, special characters, diacritics and stop words')
comparison_table['accuracy'].append(accuracy_fully_connected)
comparison_table['balance_accuracy'].append(balanced_accuracy_fully_connected)
comparison_table['f1_score'].append(f1_score_fully_connected)

# %% [markdown]
# ## [5.2]

# %% [markdown]
# ### [5.2.1]

# %%
tokenizer = Tokenizer(num_words=100000)
tokenizer.fit_on_texts(x_train)

train_sequences = tokenizer.texts_to_sequences(x_train)
validation_sequences = tokenizer.texts_to_sequences(x_validation)
test_sequences = tokenizer.texts_to_sequences(x_test)

max_length = max(len(seq) for seq in test_sequences)
x_train_padded = pad_sequences(train_sequences, maxlen=max_length, padding='post')
x_validation_padded = pad_sequences(validation_sequences, maxlen=max_length, padding='post')
x_test_padded = pad_sequences(test_sequences, maxlen=max_length, padding='post')

vocab_size = 100000  
embedding_dim = 500 

# %% [markdown]
# <div dir="rtl">
# لتحقيق هذا الطلب بعدم تدريب سابق لشعاع دخل مجموعة التدريب قمت فقط بعملية `tokenization` لأنها ضرورة لعمل النموذج فلا يستطيع التنفيذ إذا كانت البيانات بشكلها الأساسي `bag of word` وعليها قطعاً أن تأخذ شكل `victors`
# </div>

# %%
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_validation_encoded = label_encoder.transform(y_validation)
y_test_encoded = label_encoder.transform(y_test)

y_train_categorical = to_categorical(y_train_encoded)
y_validation_categorical = to_categorical(y_validation_encoded)
y_test_categorical = to_categorical(y_test_encoded)

# %% [markdown]
# <div dir="rtl">
# يتطلب النموذج بشكل اساسي أن يكون شكل شعاع الخرج من الشكل `categories` وليس `one hot encoded` مثل النموذج السابق 
# </div>

# %%
train_dataset = tf.data.Dataset.from_tensor_slices((x_train_padded, y_train_categorical)).shuffle(buffer_size=len(x_train_padded)).batch(batch_size) 
validation_dataset = tf.data.Dataset.from_tensor_slices((x_validation_padded, y_validation_categorical)).batch(batch_size)

# %% [markdown]
# <div dir="rtl">
# هذه الخلية بالتحديد يمكن أن يعمل النموذج دونها وكنه سينهي تدريبه بعد سنوات، إن لم يتم الأخذ بعين الاعتبار طريقة لتقسيم البيانات بشكل صحيح إلى `batches` وليس هذا فقط بل أيضاً طريقة ترتيب هذه الـ `batches` وهنا بالطبع استخدمت عملية الـ `shuffle`
# </div>

# %%
model_no_editing = Sequential()

model_no_editing.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length))
model_no_editing.add(Conv1D(filters=128, kernel_size=5, activation='relu'))
model_no_editing.add(MaxPooling1D(pool_size=2))
model_no_editing.add(Dropout(0.5))

model_no_editing.add(Conv1D(filters=64, kernel_size=5, activation='relu'))
model_no_editing.add(MaxPooling1D(pool_size=2))
model_no_editing.add(Dropout(0.5))

model_no_editing.add(Flatten())
model_no_editing.add(Dense(units=64, activation='relu', kernel_regularizer=regularizers.L1L2(l1=1e-6, l2=1e-5)))
model_no_editing.add(Dense(units=len(set(y_train_encoded)), activation='softmax'))

model_no_editing.compile(optimizer=Adam(learning_rate=learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])

history_no_editing = model_no_editing.fit(train_dataset, validation_data=validation_dataset, epochs=10)


# %%
loss_no_editing, accuracy_no_editing = model_no_editing.evaluate(x_test_padded, y_test_categorical)

print(f"Validation Loss: {loss_no_editing}, Validation Accuracy: {accuracy_no_editing}")


# %%
y_train_prediction_no_editing = model_no_editing.predict(x_train_padded)
y_train_prediction_no_editing = np.round(y_train_prediction_no_editing).astype(int)
y_train_prediction_no_editing = [np.argmax(arr) for arr in y_train_prediction_no_editing]

y_validation_prediction_no_editing = model_no_editing.predict(x_validation_padded)
y_validation_prediction_no_editing = np.round(y_validation_prediction_no_editing).astype(int)
y_validation_prediction_no_editing = [np.argmax(arr) for arr in y_validation_prediction_no_editing]

# %%
balanced_accuracy_no_editing = balanced_accuracy_score(y_validation_encoded, y_validation_prediction_no_editing)
f1_score_no_editing = f1_score_cal(y_train_encoded, y_train_prediction_no_editing)

# %%
# save cache
comparison_table['question_step_number'].append("5.2.1")
comparison_table['model_name'].append('cnn model | data without cleaning')
comparison_table['features'].append('encoded word')
comparison_table['model_parameters'].append('(optimizer=Adam(learning_rate=learning_rate), loss=\'categorical_crossentropy\', metrics=[\'accuracy\'])')
comparison_table['preprocessing_methods'].append("None")
comparison_table['accuracy'].append(accuracy_no_editing)
comparison_table['balance_accuracy'].append(balanced_accuracy_no_editing)
comparison_table['f1_score'].append(f1_score_no_editing)

# %% [markdown]
# ### [5.2.2]

# %%
fasttext = gensim.models.KeyedVectors.load('fasttext_model.bin')

# %%
word_index = tokenizer.word_index
embedding_dim = 500 
embedding_matrix = np.zeros((len(word_index) + 1, embedding_dim))

for word, i in word_index.items():
    if word in fasttext.key_to_index:
        embedding_matrix[i] = fasttext[word]

vocab_size = len(word_index) + 1

# %% [markdown]
# <div dir="rtl">
# استخدام نموذج `fasttext` لعملية التمثيل الشعاعي للكلمات
# </div>

# %%
model_frozen = Sequential()
model_frozen.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, weights=[embedding_matrix], input_length=max_length, trainable=False))
model_frozen.add(Conv1D(filters=128, kernel_size=5, activation='relu'))
model_frozen.add(Dropout(0.5))

model_frozen.add(MaxPooling1D(pool_size=2))
model_frozen.add(Conv1D(filters=64, kernel_size=5, activation='relu'))
model_frozen.add(MaxPooling1D(pool_size=2))
model_frozen.add(Dropout(0.5))

model_frozen.add(Flatten())
model_frozen.add(Dense(units=64, activation='relu'), kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-4))
model_frozen.add(Dense(units=len(set(y_train_encoded)), activation='softmax', kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-4)))

model_frozen.compile(optimizer=Adam(learning_rate=learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])

history_frozen = model_frozen.fit(train_dataset, validation_data=validation_dataset, epochs=10)


# %%
loss_frozen, accuracy_frozen = model_frozen.evaluate(x_test_padded, y_test_categorical)

print(f'Loss: {loss_frozen}, Accuracy: {accuracy_frozen}')


# %%
y_train_prediction_frozen = model_frozen.predict(x_train_padded)
y_train_prediction_frozen = np.round(y_train_prediction_frozen).astype(int)
y_train_prediction_frozen = [np.argmax(arr) for arr in y_train_prediction_frozen]

y_validation_prediction_frozen = model_frozen.predict(x_validation_padded)
y_validation_prediction_frozen = np.round(y_validation_prediction_frozen).astype(int)
y_validation_prediction_frozen = [np.argmax(arr) for arr in y_validation_prediction_frozen]

# %%
balanced_accuracy_frozen = balanced_accuracy_score(y_validation_encoded, y_validation_prediction_frozen)
f1_score_frozen = f1_score_cal(y_train_encoded, y_train_prediction_frozen)

# %%
# save cache
comparison_table['question_step_number'].append("5.2.2")
comparison_table['model_name'].append('cnn model | frozen embedding layer')
comparison_table['features'].append('encoded word')
comparison_table['model_parameters'].append('(optimizer=Adam(learning_rate=learning_rate), loss=\'categorical_crossentropy\', metrics=[\'accuracy\'])')
comparison_table['preprocessing_methods'].append("fasttext")
comparison_table['accuracy'].append(accuracy_frozen)
comparison_table['balance_accuracy'].append(balanced_accuracy_frozen)
comparison_table['f1_score'].append(f1_score_frozen)

# %% [markdown]
# ### [5.2.3]

# %%
model_trainable = Sequential()

model_trainable.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, weights=[embedding_matrix], input_length=max_length, trainable=True))
model_trainable.add(Conv1D(filters=128, kernel_size=5, activation='relu'))
model_trainable.add(MaxPooling1D(pool_size=2))
model_trainable.add(Dropout(0.5))

model_trainable.add(Conv1D(filters=64, kernel_size=5, activation='relu'))
model_trainable.add(MaxPooling1D(pool_size=2))
model_trainable.add(Dropout(0.5))

model_trainable.add(Flatten())    
model_trainable.add(Dense(units=32, activation='relu', kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-4)))
model_trainable.add(Dropout(0.5))

model_trainable.add(Dense(units=len(set(y_train_encoded)), activation='softmax', kernel_regularizer=regularizers.L1L2(l1=1e-5, l2=1e-4)))

model_trainable.compile(optimizer=Adam(learning_rate=learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])

history_trainable = model_trainable.fit(train_dataset, validation_data=validation_dataset, epochs=10)

# ما تنسي تشليها من هون
model_trainable.save('model_trainable.keras')
json.dump(history_trainable.history, open('history_trainable', 'w'))

# %%
loss_trainable, accuracy_trainable = model_trainable.evaluate(x_test_padded, y_test_categorical)

print(f'Loss: {loss_trainable}, Accuracy: {accuracy_trainable}')


# %%
y_train_prediction_trainable = model_trainable.predict(x_train_padded)
y_train_prediction_trainable = np.round(y_train_prediction_trainable).astype(int)
y_train_prediction_trainable = [np.argmax(arr) for arr in y_train_prediction_trainable]

y_validation_prediction_trainable = model_trainable.predict(x_validation_padded)
y_validation_prediction_trainable = np.round(y_validation_prediction_trainable).astype(int)
y_validation_prediction_trainable = [np.argmax(arr) for arr in y_validation_prediction_trainable]

# %%
balanced_accuracy_trainable = balanced_accuracy_score(y_validation_encoded, y_validation_prediction_trainable)
f1_score_trainable = f1_score_cal(y_train_encoded, y_train_prediction_trainable)

# %%
# save cache
comparison_table['question_step_number'].append("5.2.3")
comparison_table['model_name'].append('cnn model | trainable embedding layer')
comparison_table['features'].append('encoded word')
comparison_table['model_parameters'].append('(optimizer=Adam(learning_rate=learning_rate), loss=\'categorical_crossentropy\', metrics=[\'accuracy\'])')
comparison_table['preprocessing_methods'].append("fasttext")
comparison_table['accuracy'].append(accuracy_trainable)
comparison_table['balance_accuracy'].append(balanced_accuracy_trainable)
comparison_table['f1_score'].append(f1_score_trainable)

# %%
# saving models
model_fully_connected.save('fully_connected_layers_model.keras')
model_no_editing.save('model_no_editing.keras')
model_frozen.save('model_frozen.keras')
model_trainable.save('model_trainable.keras')

# saving history
json.dump(history_fully_connected.history, open('history_fully_connected', 'w'))
json.dump(history_no_editing.history, open('history_no_editing', 'w'))
json.dump(history_frozen.history, open('history_frozen', 'w'))
json.dump(history_trainable.history, open('history_trainable', 'w'))

# %% [markdown]
# <div dir="rtl">
# حفظ خرج الموديلات لتسهيل استخدامها واستدعائها لاحقاً
# </div>

# %% [markdown]
# ## [5.3]

# %%
def draw_history(name, model_type, i):
    plt.subplot(1, 4, i)
    plt.plot(model_type['loss'], label=f'Training Loss ({name})')
    plt.plot(model_type['val_loss'], label=f'Validation Loss ({name})')
    plt.title(f'{name} Embedding Layer')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

plt.figure(figsize=(14, 6))
names = ['Fully Connected', 'No Editing', 'Frozen', 'Trainable']
models = [history_fully_connected, history_no_editing, history_frozen, history_trainable]

for i in range(4):
    draw_history(names[i], models[i], i + 1)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## [5.4]

# %%
titles = ['Fully Connected Layers', 'No Editing Embedding Layer', 'Frozen Embedding Layer', 'Trainable Embedding Layer']
y_preds = [y_train_prediction_fully_connected, y_train_prediction_no_editing, y_train_prediction_frozen, y_train_prediction_trainable]

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_confusion_matrices(titles, ys, y_true):
    fig, axes = plt.subplots(1, len(ys), figsize=(20, 5))
    for i, (title, y) in enumerate(zip(titles, ys)):
        cm = confusion_matrix(y_true, y)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_true))
        disp.plot(ax=axes[i], cmap='Blues', colorbar=False)
        axes[i].set_title(f'Confusion Matrix - {title}')
    plt.tight_layout()
    plt.show()

plot_confusion_matrices(titles, y_preds, y_train_encoded)

# %% [markdown]
# <div dir="rtl">
# يبدو أن نموذج الـ `cnn with trainable embedding layer` هو صاحب أفضل أداء وفقاً للرسم البياني لأن توقعاته الخاطئة أقل بكثير من باقي النماذج
# </div>

# %% [markdown]
# ## [5.5]

# %% [markdown]
# <div dir="rtl">
# نلاحظ أن أكبر نسبة خطأ أخطئ بها النموذج الأفضل تعود لتخمين اللهجة `Gulf` حيث أنه خمن أن اللهجة هي `Gulf` عندما تكون لهجة أخرى.
# وأعتقد أن هذا يعود لانحياز البيانات للهجة المنطقة `Gulf` أكثر من غيرها
# </div>

# %% [markdown]
# ## [5.6]

# %%
def conclude_cm(x_train, y_train, x_validation, y_validation, x_test, y_test):
    tokenizer = Tokenizer(num_words=10000)
    tokenizer.fit_on_texts(x_train)

    train_sequences = tokenizer.texts_to_sequences(x_train)
    validation_sequences = tokenizer.texts_to_sequences(x_validation)
    test_sequences = tokenizer.texts_to_sequences(x_test)

    max_length = max(len(seq) for seq in test_sequences)
    x_train_padded = pad_sequences(train_sequences, maxlen=max_length, padding='post')
    x_validation_padded = pad_sequences(validation_sequences, maxlen=max_length, padding='post')
    x_test_padded = pad_sequences(test_sequences, maxlen=max_length, padding='post')

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_validation_encoded = label_encoder.transform(y_validation)
    y_test_encoded = label_encoder.transform(y_test)

    y_train_categorical = to_categorical(y_train_encoded)
    y_validation_categorical = to_categorical(y_validation_encoded)
    y_test_categorical = to_categorical(y_test_encoded)

    batch_size = 16384
    train_dataset = tf.data.Dataset.from_tensor_slices((x_train_padded, y_train_categorical)).shuffle(buffer_size=len(x_train_padded)).batch(batch_size) 
    validation_dataset = tf.data.Dataset.from_tensor_slices((x_validation_padded, y_validation_categorical)).batch(batch_size)
    
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, weights=[embedding_matrix], input_length=max_length, trainable=True))
    model.add(Conv1D(filters=128, kernel_size=5, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Conv1D(filters=64, kernel_size=5, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(units=64, activation='relu'))
    model.add(Dense(units=len(set(y_train_encoded)), activation='softmax'))

    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(train_dataset, validation_data=validation_dataset, epochs=10)

    y_prediction = model_fully_connected.predict(x_train_padded)
    y_prediction = np.round(y_prediction).astype(int)
    y_prediction = [np.argmax(arr) for arr in y_prediction]
    
    cm = confusion_matrix(y_train_encoded, y_prediction)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(y_train_encoded))
    
    return disp

# %%
x_train, y_train = load_data('train', 'country')
x_validation, y_validation = load_data('validation', 'country')
x_test, y_test = load_data('test', 'country')

dist = conclude_cm(x_train, y_train, x_validation, y_validation, x_test, y_test)

disp.plot()
plt.title('Confusion Matrix - Country - Trainable Embedding Layer')

# %% [markdown]
# <div dir="rtl">
# بالنسبة للدول لاحظنا تحسن في النتائج بسبب أن اللهجات أصبحت أقل تشابهاً وبالتالي مجموعة البيانات أقل انحيازاً
# </div>

# %%
x_train, y_train = load_data('train', 'city')
x_validation, y_validation = load_data('validation', 'city')
x_test, y_test = load_data('test', 'city')

dist = conclude_cm(x_train, y_train, x_validation, y_validation, x_test, y_test)

disp.plot()
plt.title('Confusion Matrix - City - Trainable Embedding Layer')

# %% [markdown]
# <div dir="rtl">
# التباعد الشديد بين لهجات المدن أدى لأفضل نتائج 
# </div>

# %% [markdown]
# # مهمة 06 : التمثيل الداللي
# 
# Semantic representation

# %% [markdown]
# ## [6.1]

# %%
words = list(word_index.keys())
# words = words[:100 ]
word_vectors = np.array([embedding_matrix[word_index[word]] for word in words if word in word_index])


unique_categories = list(set(y_train_encoded))
label = list(set(y_train))

colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta']
category_colors = {category: colors[i % len(colors)] for i, category in enumerate(unique_categories)}
label_colors = {category: colors[i % len(colors)] for i, category in enumerate(label)}

tsne = TSNE(n_components=2, random_state=42)
word_vectors_2d = tsne.fit_transform(word_vectors)

def reshape_arabic_text(text):
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)
    return bidi_text


# %%
plt.figure(figsize=(12, 8))
plt.title("Word Vectors Projected in 2D Space using t-SNE")
plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")
plt.legend(handles=[plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=10, label=f'{category}')

for i, word in enumerate(words):
    
    plt.scatter(word_vectors[i, 0], word_vectors[i, 1], color=category_colors[y_train_encoded[i]])
    # plt.annotate(reshape_arabic_text(word), xy=(word_vectors[i, 0], word_vectors[i, 1]), horizontalalignment='right')

              for category, color in label_colors.items()], title='Categories', loc='best')
plt.show()


# %% [markdown]
# ## [6.2]

# %%
embedding_layer = model_trainable.get_layer(index=0)
embedding_weights = embedding_layer.get_weights()[0]
cropped_embedding_weights = embedding_weights[:10000]

unique_categories = list(set(y_train_encoded))
label = list(set(y_train))

colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta']
category_colors = {category: colors[i % len(colors)] for i, category in enumerate(unique_categories)}
label_colors = {category: colors[i % len(colors)] for i, category in enumerate(label)}


# %%

tsne = TSNE(n_components=2, random_state=42)
embedding_2d = tsne.fit_transform(cropped_embedding_weights)

def reshape_arabic_text(text):
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)
    return bidi_text


# %%
plt.figure(figsize=(12, 8))
plt.title("Word Vectors Projected in 2D Space using t-SNE")
plt.xlabel("Dimension 1")
plt.ylabel("Dimension 2")


# %%

for i, word in enumerate(embedding_weights):
    plt.scatter(embedding_2d[i, 0], embedding_2d[i, 1], color=category_colors[y_train_encoded[i]])
    # plt.annotate(reshape_arabic_text(word), xy=(embedding_2d[i, 0], embedding_2d[i, 1]), horizontalalignment='right')

plt.legend(handles=[plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, markersize=10, label=f'{category}') for category, color in label_colors.items()], title='Categories', loc='best')
plt.show()


# %% [markdown]
# # Final Results

# %%
df = pd.DataFrame(comparison_table)
df

# %%
df.to_csv("Laila_Sami_Tammam.csv", index=False)


