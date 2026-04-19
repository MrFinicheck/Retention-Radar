import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

class RetentionRadarCore:
    """Ядро системы прогнозирования оттока клиентов"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_columns = []
        self.df = None
        self.last_prediction_df = None
    
    def load_data(self, file_path, callback=None):
        # Загрузка данных из CSV
        try:
            self.df = pd.read_csv(file_path)
            if 'churn' not in self.df.columns:
                raise ValueError("В файле должна быть колонка 'churn'")
            
            if callback:
                callback(f"Загружен файл: {file_path.split('/')[-1]}")
                callback(f"Размер данных: {self.df.shape[0]} строк, {self.df.shape[1]} столбцов")
                callback(f"Отток: {self.df['churn'].sum()} клиентов ({self.df['churn'].mean()*100:.1f}%)")
            
            return True
        except Exception as e:
            if callback:
                callback(f"Ошибка загрузки: {e}")
            return False
    
    def preprocess_data(self, data, fit_encoders=True):
        # Предобработка данных
        df = data.copy()
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col == 'churn':
                continue
            
            if fit_encoders:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    try:
                        df[col] = le.transform(df[col].astype(str))
                    except ValueError:
                        known_classes = set(le.classes_)
                        df[col] = df[col].apply(lambda x: str(x) if str(x) in known_classes else le.classes_[0])
                        df[col] = le.transform(df[col].astype(str))
                else:
                    df[col] = 0
        return df
    
    def train_model(self, callback=None):
        # Обучение модели
        if self.df is None:
            if callback:
                callback("Сначала загрузите данные")
            return False
        
        try:
            if callback:
                callback("Начинаем обучение модели...")
            
            df_processed = self.preprocess_data(self.df, fit_encoders=True)
            
            feature_cols = [c for c in df_processed.columns if c != 'churn']
            self.feature_columns = feature_cols
            X = df_processed[feature_cols].values
            y = df_processed['churn'].values
            
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, stratify=y
            )
            
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            self.model.fit(X_train, y_train)
            
            y_pred = self.model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            if callback:
                callback("Модель обучена (RandomForestClassifier)")
                callback(f"Точность (accuracy): {acc:.4f} ({acc*100:.2f}%)")
                callback(f"Точность (precision): {prec:.4f}")
                callback(f"Полнота (recall): {rec:.4f}")
                callback(f"F1-мера: {f1:.4f}")
            
            return {
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1': f1,
                'y_true': y_test,
                'y_pred': y_pred,
                'feature_importance': self.model.feature_importances_,
                'feature_names': self.feature_columns
            }
        except Exception as e:
            if callback:
                callback(f"Ошибка при обучении: {e}")
            return False
    
    def save_model(self, file_path, callback=None):
        # Сохранение модели в файл
        if self.model is None:
            if callback:
                callback("Нет модели для сохранения")
            return False
        try:
            joblib.dump({
                'model': self.model,
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'feature_columns': self.feature_columns
            }, file_path)
            if callback:
                callback(f"Модель сохранена в {file_path.split('/')[-1]}")
            return True
        except Exception as e:
            if callback:
                callback(f"Ошибка сохранения: {e}")
            return False
    
    def load_model(self, file_path, callback=None):
        """Загрузка модели из файла"""
        try:
            data = joblib.load(file_path)
            self.model = data['model']
            self.scaler = data['scaler']
            self.label_encoders = data['label_encoders']
            self.feature_columns = data['feature_columns']
            if callback:
                callback(f"Модель загружена из {file_path.split('/')[-1]}")
            return True
        except Exception as e:
            if callback:
                callback(f"Ошибка загрузки: {e}")
            return False
    
    def predict(self, file_path, callback=None):
        # Прогнозирование для новых клиентов
        if self.model is None:
            if callback:
                callback("Сначала обучите или загрузите модель")
            return None
        
        try:
            new_df = pd.read_csv(file_path)
            
            missing_cols = set(self.feature_columns) - set(new_df.columns)
            if missing_cols:
                if callback:
                    callback(f"Отсутствуют колонки: {missing_cols}")
                return None
            
            df_proc = self.preprocess_data(new_df[self.feature_columns], fit_encoders=False)
            X_new = self.scaler.transform(df_proc.values)
            probs = self.model.predict_proba(X_new)[:, 1]
            preds = (probs >= 0.5).astype(int)
            
            new_df['probability_churn'] = (probs * 100).round(2)
            new_df['predicted_churn'] = preds
            
            risk_df = new_df[new_df['probability_churn'] > 70]
            
            if callback:
                callback(f"Всего новых клиентов: {len(new_df)}")
                callback(f"Группа риска (вероятность > 70%): {len(risk_df)} клиентов")
                if len(risk_df) > 0:
                    callback("Клиенты в зоне риска:")
                    for idx, row in risk_df.head(10).iterrows():
                        callback(f"  Клиент {idx}: вероятность {row['probability_churn']}%")
                    if len(risk_df) > 10:
                        callback(f"  ... и ещё {len(risk_df)-10} клиентов")
            
            self.last_prediction_df = new_df
            return new_df
        except Exception as e:
            if callback:
                callback(f"Ошибка при прогнозировании: {e}")
            return None
    
    def save_report(self, file_path, callback=None):
        """Сохранение отчёта"""
        if self.last_prediction_df is None:
            if callback:
                callback("Нет результатов прогноза")
            return False
        try:
            self.last_prediction_df.to_csv(file_path, index=False, encoding='utf-8-sig')
            if callback:
                callback(f"Отчёт сохранён в {file_path.split('/')[-1]}")
            return True
        except Exception as e:
            if callback:
                callback(f"Ошибка сохранения: {e}")
            return False
    
    def get_feature_importance(self):
        """Получить важность признаков"""
        if self.model is None:
            return None
        return {
            'importance': self.model.feature_importances_,
            'names': self.feature_columns
        }
