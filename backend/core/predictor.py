import numpy as np
import pandas as pd
import joblib
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from core.data_collector import DataCollector
from core.analyzer import MatchAnalyzer
from config import Config
import logging

logger = logging.getLogger(__name__)

class Predictor:
    """Prédiction des résultats de matchs"""
    
    def __init__(self):
        self.collector = DataCollector()
        self.analyzer = MatchAnalyzer(self.collector)
        self.model = None
        self.feature_names = None
        self.load_or_create_model()
    
    def load_or_create_model(self):
        """Charge le modèle ou en crée un nouveau"""
        model_path = os.path.join(Config.MODELS_DIR, 'match_predictor.pkl')
        
        if os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error(f"Error loading model: {str(e)}")
                self.create_new_model()
        else:
            self.create_new_model()
    
    def create_new_model(self):
        """Crée un nouveau modèle"""
        logger.info("Creating new model...")
        
        # Modèle ensemble avec XGBoost
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='mlogloss'
        )
        
        logger.info("New model created")
    
    def predict_match(self, match):
        """Prédit le résultat d'un match"""
        try:
            # Extraire les features
            features = self.analyzer.extract_features(match)
            
            if self.feature_names is None:
                self.feature_names = list(features.keys())
            
            # Créer le DataFrame
            X = pd.DataFrame([features], columns=self.feature_names)
            
            # Prédiction
            if self.model is None or not hasattr(self.model, 'classes_'):
                # Modèle non entraîné, prédiction basique
                prediction = self._basic_prediction(features)
            else:
                probas = self.model.predict_proba(X)[0]
                prediction = self._format_prediction(probas, match, features)
            
            return prediction
        
        except Exception as e:
            logger.error(f"Error predicting match: {str(e)}")
            return self._basic_prediction(features if 'features' in locals() else {}, match)
    
    def _basic_prediction(self, features, match=None):
        """Prédiction basique basée sur les statistiques"""
        home_strength = (
            features.get('home_form_points', 5) * 0.3 +
            features.get('home_goals_avg', 1.5) * 0.2 +
            features.get('home_win_rate', 0.4) * 20 +
            (20 - features.get('home_position', 10)) * 0.3
        )
        
        away_strength = (
            features.get('away_form_points', 5) * 0.3 +
            features.get('away_goals_avg', 1.5) * 0.2 +
            features.get('away_win_rate', 0.4) * 20 +
            (20 - features.get('away_position', 10)) * 0.3
        )
        
        total = home_strength + away_strength
        home_prob = (home_strength / total) if total > 0 else 0.4
        away_prob = (away_strength / total) if total > 0 else 0.3
        draw_prob = 1 - home_prob - away_prob
        
        # Normaliser
        total_prob = home_prob + draw_prob + away_prob
        home_prob /= total_prob
        draw_prob /= total_prob
        away_prob /= total_prob
        
        probas = [home_prob, draw_prob, away_prob]
        
        if match:
            return self._format_prediction(probas, match, features)
        
        return {
            'prediction': 'Home' if home_prob > max(draw_prob, away_prob) else 'Draw' if draw_prob > away_prob else 'Away',
            'confidence': max(probas),
            'probabilities': {
                'home_win': round(home_prob * 100, 2),
                'draw': round(draw_prob * 100, 2),
                'away_win': round(away_prob * 100, 2)
            }
        }
    
    def _format_prediction(self, probas, match, features):
        """Formate la prédiction"""
        # probas = [home_win, draw, away_win]
        predicted_class = np.argmax(probas)
        confidence = probas[predicted_class]
        
        outcomes = ['Home Win', 'Draw', 'Away Win']
        prediction = outcomes[predicted_class]
        
        # Score estimé
        home_goals_est = max(0, round(features.get('home_goals_avg', 1.5)))
        away_goals_est = max(0, round(features.get('away_goals_avg', 1.5)))
        
        # Ajuster selon la prédiction
        if predicted_class == 0:  # Home win
            home_goals_est = max(home_goals_est, away_goals_est + 1)
        elif predicted_class == 2:  # Away win
            away_goals_est = max(away_goals_est, home_goals_est + 1)
        else:  # Draw
            away_goals_est = home_goals_est
        
        result = {
            'fixture_id': match['fixture']['id'],
            'date': match['fixture']['date'],
            'home_team': match['teams']['home']['name'],
            'away_team': match['teams']['away']['name'],
            'league': match['league']['name'],
            'prediction': prediction,
            'confidence': round(confidence * 100, 2),
            'probabilities': {
                'home_win': round(probas[0] * 100, 2),
                'draw': round(probas[1] * 100, 2),
                'away_win': round(probas[2] * 100, 2)
            },
            'estimated_score': f"{home_goals_est}-{away_goals_est}",
            'recommendation': self._get_recommendation(confidence, prediction),
            'features': {
                'home_form': features.get('home_form_points', 0),
                'away_form': features.get('away_form_points', 0),
                'home_position': features.get('home_position', 'N/A'),
                'away_position': features.get('away_position', 'N/A'),
            }
        }
        
        return result
    
    def _get_recommendation(self, confidence, prediction):
        """Génère une recommandation de pari"""
        if confidence >= 0.70:
            return f"Strong bet on {prediction}"
        elif confidence >= 0.60:
            return f"Moderate bet on {prediction}"
        elif confidence >= 0.50:
            return f"Low confidence - {prediction}"
        else:
            return "No recommendation - too uncertain"
    
    def retrain_model(self):
        """Réentraîne le modèle avec de nouvelles données"""
        try:
            logger.info("Starting model retraining...")
            
            # Collecter des données d'entraînement
            training_data = self._collect_training_data()
            
            if len(training_data) < Config.MIN_TRAINING_SAMPLES:
                return {
                    'success': False,
                    'message': f'Not enough training data. Need {Config.MIN_TRAINING_SAMPLES}, got {len(training_data)}'
                }
            
            # Préparer les données
            X, y = self._prepare_training_data(training_data)
            
            # Diviser les données
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Entraîner
            self.model.fit(X_train, y_train)
            
            # Évaluer
            train_score = self.model.score(X_train, y_train)
            test_score = self.model.score(X_test, y_test)
            
            # Sauvegarder
            model_path = os.path.join(Config.MODELS_DIR, 'match_predictor.pkl')
            joblib.dump(self.model, model_path)
            
            logger.info(f"Model retrained. Train score: {train_score:.3f}, Test score: {test_score:.3f}")
            
            return {
                'success': True,
                'train_score': round(train_score, 3),
                'test_score': round(test_score, 3),
                'training_samples': len(training_data),
                'timestamp': datetime.now().isoformat()
            }
        
        except Exception as e:
            logger.error(f"Error retraining model: {str(e)}")
            return {'success': False, 'error': str(e)}
    
    def _collect_training_data(self):
        """Collecte des données pour l'entraînement"""
        # À implémenter : collecter les résultats historiques
        # Pour l'instant, retourne des données vides
        return []
    
    def _prepare_training_data(self, data):
        """Prépare les données pour l'entraînement"""
        # À implémenter
        return None, None
    
    def get_model_info(self):
        """Retourne les informations du modèle"""
        return {
            'model_type': type(self.model).__name__ if self.model else 'None',
            'version': Config.MODEL_VERSION,
            'features_count': len(self.feature_names) if self.feature_names else 0,
            'is_trained': hasattr(self.model, 'classes_') if self.model else False,
        }