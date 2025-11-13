from flask import Blueprint, jsonify, request
from core.predictor import Predictor
from core.data_collector import DataCollector
from core.cache_manager import CacheManager
from utils.validators import validate_date, validate_league_id
import logging

api_bp = Blueprint('api', __name__)
logger = logging.getLogger(__name__)

predictor = Predictor()
collector = DataCollector()
cache = CacheManager()

@api_bp.route('/predictions', methods=['GET'])
def get_predictions():
    """Obtenir les prédictions pour une date donnée"""
    try:
        date = request.args.get('date')
        league_id = request.args.get('league')
        
        if not validate_date(date):
            return jsonify({'error': 'Invalid date format. Use YYYY-MM-DD'}), 400
        
        if league_id and not validate_league_id(league_id):
            return jsonify({'error': 'Invalid league ID'}), 400
        
        # Vérifier le cache
        cache_key = f"predictions_{date}_{league_id or 'all'}"
        cached_data = cache.get(cache_key)
        if cached_data:
            return jsonify(cached_data)
        
        # Collecter les matchs
        matches = collector.get_fixtures_by_date(date, league_id)
        
        if not matches:
            return jsonify({'message': 'No matches found', 'predictions': []}), 200
        
        # Générer les prédictions
        predictions = []
        for match in matches:
            try:
                pred = predictor.predict_match(match)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Error predicting match {match.get('fixture', {}).get('id')}: {str(e)}")
        
        response = {
            'date': date,
            'league_id': league_id,
            'total_matches': len(matches),
            'predictions': predictions
        }
        
        # Mettre en cache
        cache.set(cache_key, response, expiry_hours=6)
        
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Error in get_predictions: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@api_bp.route('/match/<int:fixture_id>', methods=['GET'])
def get_match_prediction(fixture_id):
    """Prédiction pour un match spécifique"""
    try:
        # Vérifier le cache
        cache_key = f"match_{fixture_id}"
        cached_data = cache.get(cache_key)
        if cached_data:
            return jsonify(cached_data)
        
        match = collector.get_fixture_by_id(fixture_id)
        
        if not match:
            return jsonify({'error': 'Match not found'}), 404
        
        prediction = predictor.predict_match(match)
        
        # Mettre en cache
        cache.set(cache_key, prediction, expiry_hours=12)
        
        return jsonify(prediction)
    
    except Exception as e:
        logger.error(f"Error in get_match_prediction: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@api_bp.route('/leagues', methods=['GET'])
def get_leagues():
    """Liste des ligues supportées"""
    try:
        cache_key = "supported_leagues"
        cached_data = cache.get(cache_key)
        if cached_data:
            return jsonify(cached_data)
        
        leagues = collector.get_supported_leagues()
        
        cache.set(cache_key, leagues, expiry_hours=168)  # 1 semaine
        
        return jsonify(leagues)
    
    except Exception as e:
        logger.error(f"Error in get_leagues: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@api_bp.route('/team/<int:team_id>/stats', methods=['GET'])
def get_team_stats(team_id):
    """Statistiques d'une équipe"""
    try:
        season = request.args.get('season', '2024')
        
        cache_key = f"team_stats_{team_id}_{season}"
        cached_data = cache.get(cache_key)
        if cached_data:
            return jsonify(cached_data)
        
        stats = collector.get_team_statistics(team_id, season)
        
        cache.set(cache_key, stats, expiry_hours=24)
        
        return jsonify(stats)
    
    except Exception as e:
        logger.error(f"Error in get_team_stats: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@api_bp.route('/model/info', methods=['GET'])
def get_model_info():
    """Informations sur le modèle"""
    try:
        info = predictor.get_model_info()
        return jsonify(info)
    except Exception as e:
        logger.error(f"Error in get_model_info: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@api_bp.route('/model/retrain', methods=['POST'])
def retrain_model():
    """Réentraîner le modèle"""
    try:
        result = predictor.retrain_model()
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error in retrain_model: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500