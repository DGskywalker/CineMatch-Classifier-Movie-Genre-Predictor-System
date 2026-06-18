import os
import time
import warnings
from collections import Counter

# Suppress warnings and TensorFlow informational logs
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
from colorama import init, Fore, Back, Style

# Machine learning imports
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, precision_recall_fscore_support,
    roc_curve, auc
)
import xgboost as xgb
import tensorflow as tf

# Initialize colorama
init(autoreset=True)

# -----------------------------------------------------------------------------
# 1. DATA GENERATION
# -----------------------------------------------------------------------------

def generate_synthetic_data(seed=42):
    """Generates a synthetic movie dataset with genre-specific patterns."""
    np.random.seed(seed)
    
    genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Sci-Fi']
    counts = [500, 400, 450, 350, 300]
    data = []
    
    for genre, count in zip(genres, counts):
        if genre == 'Action':
            # Budget: 80 - 300, mean: 150
            budget = np.random.normal(150, 40, count)
            # Runtime: 100 - 160, mean: 130
            runtime = np.random.normal(130, 12, count)
            # IMDB Rating: 5.5 - 8.5, mean: 6.8
            imdb = np.random.normal(6.8, 0.6, count)
            # Critic Score: 40 - 90, mean: 65
            critic = np.random.normal(65, 10, count)
            # Star Power: 7.0 - 10.0, mean: 8.5
            star = np.random.normal(8.5, 0.6, count)
            # Release Month: May-Aug heavily
            p_action = np.array([0.05, 0.05, 0.05, 0.05, 0.15, 0.15, 0.15, 0.15, 0.05, 0.05, 0.05, 0.05])
            p_action = p_action / p_action.sum()
            months = np.random.choice(
                list(range(1, 13)), 
                size=count, 
                p=p_action
            )
            # Sequel Probability: 60%
            sequels = np.random.choice([0, 1], size=count, p=[0.4, 0.6])
            
        elif genre == 'Comedy':
            # Budget: 20 - 150, mean: 60
            budget = np.random.normal(60, 25, count)
            # Runtime: 85 - 120, mean: 100
            runtime = np.random.normal(100, 7, count)
            # IMDB Rating: 5.0 - 8.0, mean: 6.5
            imdb = np.random.normal(6.5, 0.6, count)
            # Critic Score: 30 - 85, mean: 55
            critic = np.random.normal(55, 11, count)
            # Star Power: 6.0 - 9.0, mean: 7.5
            star = np.random.normal(7.5, 0.6, count)
            # Release Month: Spring/Fall (Mar-May, Sep-Nov)
            p_comedy = np.array([0.037, 0.037, 0.12, 0.12, 0.12, 0.037, 0.037, 0.037, 0.12, 0.12, 0.12, 0.088])
            p_comedy = p_comedy / p_comedy.sum()
            months = np.random.choice(
                list(range(1, 13)),
                size=count,
                p=p_comedy
            )
            # Sequel Probability: 30%
            sequels = np.random.choice([0, 1], size=count, p=[0.7, 0.3])
            
        elif genre == 'Drama':
            # Budget: 5 - 100, mean: 40
            budget = np.random.normal(40, 18, count)
            # Runtime: 110 - 210, mean: 150
            runtime = np.random.normal(150, 20, count)
            # IMDB Rating: 6.0 - 9.5, mean: 7.8
            imdb = np.random.normal(7.8, 0.7, count)
            # Critic Score: 50 - 98, mean: 75
            critic = np.random.normal(75, 10, count)
            # Star Power: 5.0 - 9.5, mean: 7.0
            star = np.random.normal(7.0, 0.8, count)
            # Release Month: Awards Season (Oct-Dec)
            p_drama = np.array([0.037, 0.037, 0.037, 0.037, 0.037, 0.037, 0.037, 0.037, 0.044, 0.22, 0.22, 0.22])
            p_drama = p_drama / p_drama.sum()
            months = np.random.choice(
                list(range(1, 13)),
                size=count,
                p=p_drama
            )
            # Sequel Probability: 10%
            sequels = np.random.choice([0, 1], size=count, p=[0.9, 0.1])
            
        elif genre == 'Horror':
            # Budget: 2 - 50, mean: 15
            budget = np.random.normal(15, 8, count)
            # Runtime: 80 - 120, mean: 95
            runtime = np.random.normal(95, 8, count)
            # IMDB Rating: 4.0 - 7.5, mean: 6.0
            imdb = np.random.normal(6.0, 0.7, count)
            # Critic Score: 20 - 80, mean: 45
            critic = np.random.normal(45, 12, count)
            # Star Power: 3.0 - 7.0, mean: 5.0
            star = np.random.normal(5.0, 0.8, count)
            # Release Month: Pre-Halloween (Sep-Oct)
            p_horror = np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.30, 0.30, 0.04, 0.04])
            p_horror = p_horror / p_horror.sum()
            months = np.random.choice(
                list(range(1, 13)),
                size=count,
                p=p_horror
            )
            # Sequel Probability: 40%
            sequels = np.random.choice([0, 1], size=count, p=[0.6, 0.4])
            
        elif genre == 'Sci-Fi':
            # Budget: 60 - 250, mean: 140
            budget = np.random.normal(140, 35, count)
            # Runtime: 110 - 170, mean: 140
            runtime = np.random.normal(140, 12, count)
            # IMDB Rating: 5.5 - 8.5, mean: 7.0
            imdb = np.random.normal(7.0, 0.6, count)
            # Critic Score: 40 - 95, mean: 68
            critic = np.random.normal(68, 11, count)
            # Star Power: 6.5 - 9.5, mean: 8.0
            star = np.random.normal(8.0, 0.6, count)
            # Release Month: Summer/Holiday (Jun-Aug, Nov-Dec)
            p_scifi = np.array([0.043, 0.043, 0.043, 0.043, 0.043, 0.14, 0.14, 0.14, 0.043, 0.043, 0.14, 0.14])
            p_scifi = p_scifi / p_scifi.sum()
            months = np.random.choice(
                list(range(1, 13)),
                size=count,
                p=p_scifi
            )
            # Sequel Probability: 50%
            sequels = np.random.choice([0, 1], size=count, p=[0.5, 0.5])
            
        genre_df = pd.DataFrame({
            'budget_millions': budget,
            'runtime_minutes': runtime,
            'imdb_rating': imdb,
            'critic_score': critic,
            'star_power': star,
            'release_month': months,
            'is_sequel': sequels,
            'genre': [genre] * count
        })
        data.append(genre_df)
        
    df = pd.concat(data, ignore_index=True)
    
    # Add 10% random noise to all features to make it realistic
    # Numerical features noise
    numerical_cols = ['budget_millions', 'runtime_minutes', 'imdb_rating', 'critic_score', 'star_power']
    for col in numerical_cols:
        col_std = df[col].std()
        noise = np.random.normal(0, 0.1 * col_std, size=len(df))
        df[col] = df[col] + noise
        
    # Categorical noise
    # release_month: 10% probability of a random month
    mask_month = np.random.random(len(df)) < 0.1
    df.loc[mask_month, 'release_month'] = np.random.choice(list(range(1, 13)), size=mask_month.sum())
    
    # is_sequel: 10% probability of being flipped
    mask_sequel = np.random.random(len(df)) < 0.1
    df.loc[mask_sequel, 'is_sequel'] = 1 - df.loc[mask_sequel, 'is_sequel']
    
    # Clip numerical variables to overall boundaries and round
    df['budget_millions'] = np.clip(df['budget_millions'], 1.0, 300.0)
    df['runtime_minutes'] = np.clip(df['runtime_minutes'], 60.0, 240.0).round().astype(int)
    df['imdb_rating'] = np.clip(df['imdb_rating'], 1.0, 10.0).round(1)
    df['critic_score'] = np.clip(df['critic_score'], 0.0, 100.0).round().astype(int)
    df['star_power'] = np.clip(df['star_power'], 1.0, 10.0).round(1)
    df['release_month'] = np.clip(df['release_month'], 1, 12).astype(int)
    df['is_sequel'] = np.clip(df['is_sequel'], 0, 1).astype(int)
    
    return df

# -----------------------------------------------------------------------------
# 2. FEATURE ENGINEERING & PREPROCESSING
# -----------------------------------------------------------------------------

def preprocess_data(df, is_training=True, scaler=None, category_mappings=None):
    """Applies feature engineering and prepares scaled/unscaled datasets."""
    df_feat = df.copy()
    
    # Feature Engineering
    # 1. budget_category: Low (<$50M), Medium ($50-150M), High (>$150M)
    df_feat['budget_category'] = pd.cut(
        df_feat['budget_millions'], 
        bins=[0, 50, 150, np.inf], 
        labels=['Low', 'Medium', 'High']
    )
    
    # 2. runtime_category: Short (<100min), Medium (100-150min), Long (>150min)
    df_feat['runtime_category'] = pd.cut(
        df_feat['runtime_minutes'], 
        bins=[0, 100, 150, np.inf], 
        labels=['Short', 'Medium', 'Long']
    )
    
    # 3. season: Spring (Mar-May), Summer (Jun-Aug), Fall (Sep-Nov), Winter (Dec-Feb)
    month_to_season = {
        1: 'Winter', 2: 'Winter', 3: 'Spring', 4: 'Spring', 5: 'Spring',
        6: 'Summer', 7: 'Summer', 8: 'Summer', 9: 'Fall', 10: 'Fall',
        11: 'Fall', 12: 'Winter'
    }
    df_feat['season'] = df_feat['release_month'].map(month_to_season)
    
    # 4. award_season: 1 if month in Oct-Dec, else 0
    df_feat['award_season'] = df_feat['release_month'].isin([10, 11, 12]).astype(int)
    
    # 5. blockbuster_potential: budget * star_power / 100
    df_feat['blockbuster_potential'] = df_feat['budget_millions'] * df_feat['star_power'] / 100.0
    
    # Encode categorical features ordinally
    if is_training:
        category_mappings = {
            'budget_category': {'Low': 0, 'Medium': 1, 'High': 2},
            'runtime_category': {'Short': 0, 'Medium': 1, 'Long': 2},
            'season': {'Spring': 0, 'Summer': 1, 'Fall': 2, 'Winter': 3}
        }
        
    df_feat['budget_category'] = df_feat['budget_category'].map(category_mappings['budget_category']).astype(int)
    df_feat['runtime_category'] = df_feat['runtime_category'].map(category_mappings['runtime_category']).astype(int)
    df_feat['season'] = df_feat['season'].map(category_mappings['season']).astype(int)
    
    # Feature columns order
    feature_cols = [
        'budget_millions', 'runtime_minutes', 'imdb_rating', 'critic_score', 
        'star_power', 'release_month', 'is_sequel', 
        'budget_category', 'runtime_category', 'season', 
        'award_season', 'blockbuster_potential'
    ]
    
    X = df_feat[feature_cols].values
    
    if is_training:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        return X, X_scaled, scaler, category_mappings
    else:
        X_scaled = scaler.transform(X)
        return X, X_scaled

# -----------------------------------------------------------------------------
# 3. CUSTOM NN TRAINING CALLBACK
# -----------------------------------------------------------------------------

class CustomPrintCallback(tf.keras.callbacks.Callback):
    """Custom callback to print training progress at specific intervals."""
    def on_epoch_end(self, epoch, logs=None):
        display_epoch = epoch + 1
        if display_epoch == 1 or display_epoch % 10 == 0 or display_epoch == 50:
            loss = logs.get('loss', 0.0)
            accuracy = logs.get('accuracy', 0.0)
            val_loss = logs.get('val_loss', 0.0)
            val_accuracy = logs.get('val_accuracy', 0.0)
            print(f"   Epoch {display_epoch}/50 - loss: {loss:.4f} - accuracy: {accuracy:.4f} - val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f}")

# -----------------------------------------------------------------------------
# 4. CROSS VALIDATION
# -----------------------------------------------------------------------------

def run_cross_validation(X_raw, X_scaled, y, classes):
    """Runs 5-fold cross-validation on all 4 models and returns average metrics."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    metrics = {
        'Random Forest': {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []},
        'XGBoost': {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []},
        'Neural Networks': {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []},
        'LDA': {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []}
    }
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_raw, y)):
        X_tr_raw, X_val_raw = X_raw[train_idx], X_raw[val_idx]
        X_tr_sc, X_val_sc = X_scaled[train_idx], X_scaled[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        
        # 1. Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        rf.fit(X_tr_raw, y_tr)
        rf_pred = rf.predict(X_val_raw)
        rf_prob = rf.predict_proba(X_val_raw)
        metrics['Random Forest']['acc'].append(accuracy_score(y_val, rf_pred))
        metrics['Random Forest']['prec'].append(precision_score(y_val, rf_pred, average='macro'))
        metrics['Random Forest']['rec'].append(recall_score(y_val, rf_pred, average='macro'))
        metrics['Random Forest']['f1'].append(f1_score(y_val, rf_pred, average='macro'))
        metrics['Random Forest']['auc'].append(roc_auc_score(y_val, rf_prob, multi_class='ovr', average='macro'))
        
        # 2. XGBoost
        xgb_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, eval_metric='mlogloss')
        xgb_model.fit(X_tr_raw, y_tr)
        xgb_pred = xgb_model.predict(X_val_raw)
        xgb_prob = xgb_model.predict_proba(X_val_raw)
        metrics['XGBoost']['acc'].append(accuracy_score(y_val, xgb_pred))
        metrics['XGBoost']['prec'].append(precision_score(y_val, xgb_pred, average='macro'))
        metrics['XGBoost']['rec'].append(recall_score(y_val, xgb_pred, average='macro'))
        metrics['XGBoost']['f1'].append(f1_score(y_val, xgb_pred, average='macro'))
        metrics['XGBoost']['auc'].append(roc_auc_score(y_val, xgb_prob, multi_class='ovr', average='macro'))
        
        # 3. Neural Network
        nn_model = tf.keras.models.Sequential([
            tf.keras.layers.Dense(64, activation='relu', input_shape=(X_tr_sc.shape[1],)),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(5, activation='softmax')
        ])
        nn_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                         loss='sparse_categorical_crossentropy',
                         metrics=['accuracy'])
        
        # Train silently for CV
        nn_model.fit(X_tr_sc, y_tr, epochs=30, batch_size=32, verbose=0)
        nn_prob = nn_model.predict(X_val_sc, verbose=0)
        nn_pred = np.argmax(nn_prob, axis=1)
        
        metrics['Neural Networks']['acc'].append(accuracy_score(y_val, nn_pred))
        metrics['Neural Networks']['prec'].append(precision_score(y_val, nn_pred, average='macro'))
        metrics['Neural Networks']['rec'].append(recall_score(y_val, nn_pred, average='macro'))
        metrics['Neural Networks']['f1'].append(f1_score(y_val, nn_pred, average='macro'))
        metrics['Neural Networks']['auc'].append(roc_auc_score(y_val, nn_prob, multi_class='ovr', average='macro'))
        
        # 4. LDA
        lda = LinearDiscriminantAnalysis(solver='svd')
        lda.fit(X_tr_sc, y_tr)
        lda_pred = lda.predict(X_val_sc)
        lda_prob = lda.predict_proba(X_val_sc)
        metrics['LDA']['acc'].append(accuracy_score(y_val, lda_pred))
        metrics['LDA']['prec'].append(precision_score(y_val, lda_pred, average='macro'))
        metrics['LDA']['rec'].append(recall_score(y_val, lda_pred, average='macro'))
        metrics['LDA']['f1'].append(f1_score(y_val, lda_pred, average='macro'))
        metrics['LDA']['auc'].append(roc_auc_score(y_val, lda_prob, multi_class='ovr', average='macro'))
        
    cv_results = {}
    for name, m in metrics.items():
        cv_results[name] = {
            'Accuracy': np.mean(m['acc']),
            'Precision': np.mean(m['prec']),
            'Recall': np.mean(m['rec']),
            'F1-Score': np.mean(m['f1']),
            'Macro-AUC': np.mean(m['auc'])
        }
    return cv_results

# -----------------------------------------------------------------------------
# 5. VISUALIZATIONS GENERATOR
# -----------------------------------------------------------------------------

def generate_plots(df, X_test, X_test_scaled, y_test, rf, xgb_model, nn_model, lda, cv_results, classes):
    """Generates and saves the six required diagnostic visualizations."""
    os.makedirs('outputs', exist_ok=True)
    
    # 1. Genre distribution pie chart
    plt.figure(figsize=(6, 6))
    genre_counts = df['genre'].value_counts()
    colors = sns.color_palette('pastel')[0:5]
    plt.pie(genre_counts, labels=genre_counts.index, autopct='%1.1f%%', startangle=140, colors=colors)
    plt.title('Genre Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/genre_distribution.png', dpi=300)
    plt.close()
    
    # 2. Feature correlation heatmap (7 raw features)
    plt.figure(figsize=(8, 6))
    raw_features = ['budget_millions', 'runtime_minutes', 'imdb_rating', 'critic_score', 'star_power', 'release_month', 'is_sequel']
    sns.heatmap(df[raw_features].corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/feature_correlation.png', dpi=300)
    plt.close()
    
    # 3. Algorithm accuracy comparison bar chart
    plt.figure(figsize=(8, 5))
    models = list(cv_results.keys())
    accuracies = [cv_results[m]['Accuracy'] * 100 for m in models]
    ax = sns.barplot(x=models, y=accuracies, palette='viridis')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 100)
    plt.title('Algorithm Accuracy Comparison (5-Fold CV)', fontsize=14, fontweight='bold')
    for i, val in enumerate(accuracies):
        ax.text(i, val + 1, f"{val:.1f}%", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig('outputs/model_comparison.png', dpi=300)
    plt.close()
    
    # 4. Confusion matrices subplot grid (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    model_preds = {
        'Random Forest': rf.predict(X_test),
        'XGBoost': xgb_model.predict(X_test),
        'Neural Networks': np.argmax(nn_model.predict(X_test_scaled, verbose=0), axis=1),
        'LDA': lda.predict(X_test_scaled)
    }
    
    for i, (name, y_pred) in enumerate(model_preds.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=classes, yticklabels=classes)
        axes[i].set_title(f'Confusion Matrix: {name}', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('Actual')
        
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix_all.png', dpi=300)
    plt.close()
    
    # 5. Feature importance plots (Random Forest & XGBoost)
    feature_names = [
        'budget_millions', 'runtime_minutes', 'imdb_rating', 'critic_score', 
        'star_power', 'release_month', 'is_sequel', 
        'budget_category', 'runtime_category', 'season', 
        'award_season', 'blockbuster_potential'
    ]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    rf_importances = rf.feature_importances_
    indices_rf = np.argsort(rf_importances)[::-1]
    sns.barplot(x=rf_importances[indices_rf], y=np.array(feature_names)[indices_rf], ax=ax1, palette='mako')
    ax1.set_title('Feature Importance (Random Forest)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Relative Importance')
    
    xgb_importances = xgb_model.feature_importances_
    indices_xgb = np.argsort(xgb_importances)[::-1]
    sns.barplot(x=xgb_importances[indices_xgb], y=np.array(feature_names)[indices_xgb], ax=ax2, palette='mako')
    ax2.set_title('Feature Importance (XGBoost)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Relative Importance')
    
    plt.tight_layout()
    plt.savefig('outputs/feature_importance.png', dpi=300)
    plt.close()
    
    # 6. ROC Curves (One-vs-Rest) for best model
    best_model_name = max(cv_results, key=lambda k: cv_results[k]['Accuracy'])
    from sklearn.preprocessing import label_binarize
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3, 4])
    
    if best_model_name == 'Random Forest':
        y_prob = rf.predict_proba(X_test)
    elif best_model_name == 'XGBoost':
        y_prob = xgb_model.predict_proba(X_test)
    elif best_model_name == 'Neural Networks':
        y_prob = nn_model.predict(X_test_scaled, verbose=0)
    else:
        y_prob = lda.predict_proba(X_test_scaled)
        
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(5):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    plt.figure(figsize=(8, 6))
    colors = ['blue', 'red', 'green', 'purple', 'orange']
    for i, color in zip(range(5), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'ROC curve of {classes[i]} (AUC = {roc_auc[i]:.2f})')
                 
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves (One-vs-Rest) - {best_model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('outputs/roc_curves.png', dpi=300)
    plt.close()

# -----------------------------------------------------------------------------
# 6. INPUT VALIDATION HELPER
# -----------------------------------------------------------------------------

def prompt_input(prompt_text, val_type, val_range, var_name):
    """Prompts and validates CLI input in the terminal."""
    while True:
        try:
            val_str = input(prompt_text).strip()
            val = val_type(val_str)
            if val < val_range[0] or val > val_range[1]:
                print(f"{Fore.RED}❌ Invalid input: {var_name} must be between {val_range[0]} and {val_range[1]}{Style.RESET_ALL}")
                print("Please try again: ", end="")
                continue
            return val
        except ValueError:
            print(f"{Fore.RED}❌ Invalid input: Please enter a valid {val_type.__name__}{Style.RESET_ALL}")
            print("Please try again: ", end="")

# -----------------------------------------------------------------------------
# 7. MAIN INTERACTIVE EXECUTION
# -----------------------------------------------------------------------------

def main():
    print("=" * 80)
    print(f"{Fore.CYAN}{Style.BRIGHT}MOVIE GENRE PREDICTOR - MULTI-CLASS CLASSIFICATION SYSTEM{Style.RESET_ALL}")
    print("=" * 80)
    print("🎬 Initializing system...\n")
    
    # Step 1: Generate Dataset
    df = generate_synthetic_data(seed=42)
    print("✅ Synthetic movie dataset generated: 2000 movies")
    print("📊 Genre distribution:")
    
    # Print Distribution with bar
    genre_counts = df['genre'].value_counts()
    total = len(df)
    for g, count in genre_counts.items():
        pct = (count / total) * 100.0
        bar_len = int(round(pct * 0.8))  # Scale bar to terminal width
        bar = "█" * bar_len
        print(f"   {g:<6}: {count} ({pct:.1f}%) {bar}")
    print()
    
    # Step 2: Fit encoders and transformers
    le = LabelEncoder()
    df['genre_encoded'] = le.fit_transform(df['genre'])
    classes = le.classes_  # Action, Comedy, Drama, Horror, Sci-Fi
    
    # Preprocess
    X_raw_all, X_sc_all, scaler, cat_mappings = preprocess_data(df, is_training=True)
    y_all = df['genre_encoded'].values
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    # Pre-split scaled sets
    X_train_scaled, X_test_scaled, _, _ = preprocess_data(df, is_training=True)
    X_train_scaled, X_test_scaled, _, _ = train_test_split(
        X_sc_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    
    # Step 3: Run Cross Validation (Silently)
    cv_results = run_cross_validation(X_train, X_train_scaled, y_train, classes)
    
    # Step 4: Final Fitting on Train Split
    # 4.1. Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    start_time = time.time()
    rf.fit(X_train, y_train)
    rf_time = time.time() - start_time
    print(f"🔄 Training Random Forest... ({rf_time:.1f}s)")
    
    # 4.2. XGBoost
    xgb_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, eval_metric='mlogloss')
    start_time = time.time()
    xgb_model.fit(X_train, y_train)
    xgb_time = time.time() - start_time
    print(f"🔄 Training XGBoost... ({xgb_time:.1f}s)")
    
    # 4.3. Neural Networks
    print("🔄 Training Neural Networks...")
    nn_model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(5, activation='softmax')
    ])
    nn_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    start_time = time.time()
    nn_model.fit(
        X_train_scaled, y_train, 
        epochs=50, 
        batch_size=32, 
        validation_split=0.1, 
        callbacks=[CustomPrintCallback()],
        verbose=0
    )
    nn_time = time.time() - start_time
    print(f"   ✅ Neural Networks training complete! ({nn_time:.1f}s)")
    
    # 4.4. LDA
    lda = LinearDiscriminantAnalysis(solver='svd')
    start_time = time.time()
    lda.fit(X_train_scaled, y_train)
    lda_time = time.time() - start_time
    print(f"🔄 Training LDA... ({lda_time:.1f}s)\n")
    
    # Step 5: Print Evaluation Summary
    best_model_name = max(cv_results, key=lambda k: cv_results[k]['Accuracy'])
    
    print("=" * 80)
    print(f"{Fore.CYAN}{Style.BRIGHT}MODEL PERFORMANCE EVALUATION (5-Fold Cross Validation){Style.RESET_ALL}")
    print("=" * 80)
    
    comparison_table = []
    for name, metrics in cv_results.items():
        comparison_table.append([
            name,
            f"{metrics['Accuracy']*100:.1f}%",
            f"{metrics['Precision']*100:.1f}%",
            f"{metrics['Recall']*100:.1f}%",
            f"{metrics['F1-Score']*100:.1f}%",
            f"{metrics['Macro-AUC']:.2f}"
        ])
        
    print(tabulate(
        comparison_table, 
        headers=["Algorithm", "Accuracy", "Precision", "Recall", "F1-Score", "Macro-AUC"], 
        tablefmt="pipe"
    ))
    print()
    
    # Per-Class breakdown of best model
    # Get predictions on the test set for the best model
    if best_model_name == 'Random Forest':
        y_test_pred = rf.predict(X_test)
    elif best_model_name == 'XGBoost':
        y_test_pred = xgb_model.predict(X_test)
    elif best_model_name == 'Neural Networks':
        y_test_pred = np.argmax(nn_model.predict(X_test_scaled, verbose=0), axis=1)
    else:
        y_test_pred = lda.predict(X_test_scaled)
        
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_test_pred, labels=[0, 1, 2, 3, 4])
    
    print(f"Per-Class Performance ({best_model_name} - Best Model):")
    per_class_table = []
    for i, cls in enumerate(classes):
        per_class_table.append([
            cls,
            f"{precision[i]*100:.1f}%",
            f"{recall[i]*100:.1f}%",
            f"{f1[i]*100:.1f}%",
            int(support[i])
        ])
        
    print(tabulate(
        per_class_table,
        headers=["Class", "Precision", "Recall", "F1-Score", "Support"],
        tablefmt="pipe"
    ))
    print()
    print(f"🏆 {Fore.GREEN}{Style.BRIGHT}Best performing algorithm: {best_model_name} (Accuracy: {cv_results[best_model_name]['Accuracy']*100:.1f}%){Style.RESET_ALL}\n")
    
    # Save plots
    print("📊 Generating confusion matrices...")
    generate_plots(df, X_test, X_test_scaled, y_test, rf, xgb_model, nn_model, lda, cv_results, classes)
    print("💾 Confusion matrices saved to: outputs/confusion_matrix_all.png")
    print("📊 Feature importance plots generated...")
    print("💾 Feature importance saved to: outputs/feature_importance.png\n")
    
    # Step 6: Interactive loop
    while True:
        print("=" * 80)
        print(f"{Fore.CYAN}{Style.BRIGHT}🎬 MOVIE GENRE PREDICTION MODULE{Style.RESET_ALL}")
        print("=" * 80)
        
        # User input prompts with validation
        budget_millions = prompt_input("Enter movie budget (in millions USD, 1-300): ", float, [1.0, 300.0], "budget_millions")
        runtime_minutes = prompt_input("Enter movie runtime (in minutes, 60-240): ", int, [60, 240], "runtime_minutes")
        imdb_rating = prompt_input("Enter IMDb rating (1.0-10.0): ", float, [1.0, 10.0], "imdb_rating")
        critic_score = prompt_input("Enter critic score (0-100): ", float, [0.0, 100.0], "critic_score")
        star_power = prompt_input("Enter star power (1.0-10.0): ", float, [1.0, 10.0], "star_power")
        release_month = prompt_input("Enter release month (1-12): ", int, [1, 12], "release_month")
        is_sequel = prompt_input("Is this a sequel? (0=No, 1=Yes): ", int, [0, 1], "is_sequel")
        
        # Single prediction dataframe
        user_df = pd.DataFrame([{
            'budget_millions': budget_millions,
            'runtime_minutes': runtime_minutes,
            'imdb_rating': imdb_rating,
            'critic_score': critic_score,
            'star_power': star_power,
            'release_month': release_month,
            'is_sequel': is_sequel
        }])
        
        # Preprocess single sample
        user_raw, user_scaled = preprocess_data(
            user_df, is_training=False, scaler=scaler, category_mappings=cat_mappings
        )
        
        # Predict on all 4 models
        # Random Forest
        rf_p_idx = rf.predict(user_raw)[0]
        rf_prob = rf.predict_proba(user_raw)[0]
        rf_conf = rf_prob[rf_p_idx] * 100.0
        rf_genre = classes[rf_p_idx].upper()
        
        # XGBoost
        xgb_p_idx = xgb_model.predict(user_raw)[0]
        xgb_prob = xgb_model.predict_proba(user_raw)[0]
        xgb_conf = xgb_prob[xgb_p_idx] * 100.0
        xgb_genre = classes[xgb_p_idx].upper()
        
        # Neural Network
        nn_prob = nn_model.predict(user_scaled, verbose=0)[0]
        nn_p_idx = np.argmax(nn_prob)
        nn_conf = nn_prob[nn_p_idx] * 100.0
        nn_genre = classes[nn_p_idx].upper()
        
        # LDA
        lda_p_idx = lda.predict(user_scaled)[0]
        lda_prob = lda.predict_proba(user_scaled)[0]
        lda_conf = lda_prob[lda_p_idx] * 100.0
        lda_genre = classes[lda_p_idx].upper()
        
        # Consensus check
        preds = [rf_genre, xgb_genre, nn_genre, lda_genre]
        counter = Counter(preds)
        consensus_genre, consensus_count = counter.most_common(1)[0]
        
        # Status calculation: ✅ if matches consensus and confidence >= 50% (or just matches consensus), else ⚠️
        rf_status = "✅" if rf_genre == consensus_genre else "⚠️"
        xgb_status = "✅" if xgb_genre == consensus_genre else "⚠️"
        nn_status = "✅" if nn_genre == consensus_genre else "⚠️"
        lda_status = "✅" if lda_genre == consensus_genre else "⚠️"
        
        # Print comparison table
        print()
        print("=" * 80)
        print(f"{Fore.CYAN}{Style.BRIGHT}MOVIE GENRE PREDICTION - ALGORITHM COMPARISON{Style.RESET_ALL}")
        print("=" * 80)
        sequel_str = "Yes" if is_sequel == 1 else "No"
        print(f"Movie: Budget=${budget_millions}M | Runtime={runtime_minutes}min | Rating={imdb_rating} | Critic={int(critic_score)} | ")
        print(f"       Star={star_power} | Month={release_month} | Sequel={sequel_str}\n")
        
        print(f"{Fore.WHITE}{Style.BRIGHT}Algorithm           | Predicted Genre | Confidence | Status{Style.RESET_ALL}")
        print("-" * 65)
        print(f"Random Forest       | {rf_genre:<15} | {rf_conf:.1f}%      | {rf_status}")
        print(f"XGBoost             | {xgb_genre:<15} | {xgb_conf:.1f}%      | {xgb_status}")
        print(f"Neural Networks     | {nn_genre:<15} | {nn_conf:.1f}%      | {nn_status}")
        print(f"LDA                 | {lda_genre:<15} | {lda_conf:.1f}%      | {lda_status}")
        print()
        
        # Genre Confidence Breakdown (Average of all models)
        print("Genre Confidence Breakdown (Average of all models):")
        avg_probs = (rf_prob + xgb_prob + nn_prob + lda_prob) / 4.0
        sorted_indices = np.argsort(avg_probs)[::-1]
        for idx in sorted_indices:
            genre_name = classes[idx].upper()
            prob_pct = avg_probs[idx] * 100.0
            num_blocks = int(round(prob_pct / 4.375))
            if prob_pct > 0 and num_blocks == 0:
                num_blocks = 1
            bar = "█" * num_blocks
            print(f"{genre_name:<8} | {bar} {prob_pct:.1f}%")
        print()
        
        # Final recommendation
        matching_confs = []
        if rf_genre == consensus_genre: matching_confs.append(rf_conf)
        if xgb_genre == consensus_genre: matching_confs.append(xgb_conf)
        if nn_genre == consensus_genre: matching_confs.append(nn_conf)
        if lda_genre == consensus_genre: matching_confs.append(lda_conf)
        avg_consensus_conf = np.mean(matching_confs)
        
        print(f"FINAL RECOMMENDATION: {Fore.GREEN}{Style.BRIGHT}{consensus_genre}{Style.RESET_ALL}")
        print(f"✅ Consensus: {consensus_count}/4 algorithms agree")
        print(f"📊 Average Confidence: {avg_consensus_conf:.1f}%\n")
        
        # Genre-specific hit text
        if consensus_genre == 'ACTION':
            print(f"{Fore.YELLOW}This movie is most likely an ACTION blockbuster!{Style.RESET_ALL}")
        elif consensus_genre == 'COMEDY':
            print(f"{Fore.YELLOW}This movie is most likely a COMEDY hit!{Style.RESET_ALL}")
        elif consensus_genre == 'DRAMA':
            print(f"{Fore.YELLOW}This movie is most likely a DRAMA masterpiece!{Style.RESET_ALL}")
        elif consensus_genre == 'HORROR':
            print(f"{Fore.YELLOW}This movie is most likely a thrilling HORROR film!{Style.RESET_ALL}")
        elif consensus_genre == 'SCI-FI':
            print(f"{Fore.YELLOW}This movie is most likely a mind-bending SCI-FI adventure!{Style.RESET_ALL}")
            
        # Key indicators
        indicators = []
        if budget_millions > 120: indicators.append("High budget")
        elif budget_millions < 30: indicators.append("Low budget")
        if runtime_minutes > 140: indicators.append("Long runtime")
        elif runtime_minutes < 100: indicators.append("Short runtime")
        if star_power > 7.5: indicators.append("Strong star power")
        elif star_power < 5.0: indicators.append("Low star power")
        if release_month in [6, 7, 8]: indicators.append("Summer release")
        elif release_month in [10, 11, 12]: indicators.append("Award season release")
        elif release_month in [3, 4, 5]: indicators.append("Spring release")
        if is_sequel == 1: indicators.append("Sequel")
        
        indicator_str = ", ".join(indicators) if indicators else "Standard features"
        print(f"Key indicators: {indicator_str}")
        print("=" * 80)
        
        # Repeat prompt
        quit_choice = input("\nPress 'q' to quit or any key to predict again: ").strip().lower()
        if quit_choice == 'q':
            print(f"\n🎬 {Fore.CYAN}Exiting Movie Genre Predictor. Have a great day!{Style.RESET_ALL}")
            break
        print("\n")

if __name__ == '__main__':
    main()
