import requests
import logging
from datetime import datetime, timedelta
from config import Config

logger = logging.getLogger(__name__)

class DataCollector:
    """Collecte des données depuis l'API football"""
    
    def __init__(self):
        self.api_key = Config.API_FOOTBALL_KEY
        self.base_url = Config.API_FOOTBALL_URL
        self.headers = {
            'x-rapidapi-key': self.api_key,
            'x-rapidapi-host': 'api-football-v1.p.rapidapi.com'
        }
    
    def _make_request(self, endpoint, params=None):
        """Effectue une requête à l'API"""
        try:
            url = f"{self.base_url}/{endpoint}"
            response = requests.get(url, headers=self.headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('errors'):
                logger.error(f"API errors: {data['errors']}")
                return None
            
            return data.get('response', [])
        
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {str(e)}")
            return None
    
    def get_fixtures_by_date(self, date, league_id=None):
        """Récupère les matchs pour une date"""
        params = {'date': date}
        
        if league_id:
            params['league'] = league_id
        else:
            params['league'] = ','.join(map(str, Config.TOP_LEAGUES))
        
        fixtures = self._make_request('fixtures', params)
        return fixtures if fixtures else []
    
    def get_fixture_by_id(self, fixture_id):
        """Récupère un match par son ID"""
        params = {'id': fixture_id}
        fixtures = self._make_request('fixtures', params)
        return fixtures[0] if fixtures else None
    
    def get_team_statistics(self, team_id, season='2024'):
        """Récupère les statistiques d'une équipe"""
        params = {
            'team': team_id,
            'season': season
        }
        stats = self._make_request('teams/statistics', params)
        return stats if stats else {}
    
    def get_head_to_head(self, team1_id, team2_id, last=10):
        """Récupère les confrontations directes"""
        params = {
            'h2h': f"{team1_id}-{team2_id}",
            'last': last
        }
        h2h = self._make_request('fixtures/headtohead', params)
        return h2h if h2h else []
    
    def get_team_last_matches(self, team_id, last=10):
        """Récupère les derniers matchs d'une équipe"""
        params = {
            'team': team_id,
            'last': last
        }
        matches = self._make_request('fixtures', params)
        return matches if matches else []
    
    def get_league_standings(self, league_id, season='2024'):
        """Récupère le classement d'une ligue"""
        params = {
            'league': league_id,
            'season': season
        }
        standings = self._make_request('standings', params)
        return standings if standings else []
    
    def get_supported_leagues(self):
        """Retourne les ligues supportées"""
        leagues_info = []
        
        for league_id in Config.TOP_LEAGUES:
            params = {'id': league_id}
            league = self._make_request('leagues', params)
            
            if league:
                leagues_info.append({
                    'id': league[0]['league']['id'],
                    'name': league[0]['league']['name'],
                    'country': league[0]['country']['name'],
                    'logo': league[0]['league']['logo']
                })
        
        return leagues_info
    
    def get_team_form(self, team_id, last_n=5):
        """Calcule la forme d'une équipe (derniers matchs)"""
        matches = self.get_team_last_matches(team_id, last=last_n)
        
        if not matches:
            return {'form': 'N/A', 'points': 0, 'wins': 0, 'draws': 0, 'losses': 0}
        
        wins = draws = losses = points = 0
        form_string = ""
        
        for match in matches[:last_n]:
            home_team = match['teams']['home']['id']
            home_goals = match['goals']['home']
            away_goals = match['goals']['away']
            
            if match['fixture']['status']['short'] != 'FT':
                continue
            
            is_home = home_team == team_id
            team_goals = home_goals if is_home else away_goals
            opponent_goals = away_goals if is_home else home_goals
            
            if team_goals > opponent_goals:
                wins += 1
                points += 3
                form_string += "W"
            elif team_goals == opponent_goals:
                draws += 1
                points += 1
                form_string += "D"
            else:
                losses += 1
                form_string += "L"
        
        return {
            'form': form_string,
            'points': points,
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'matches_played': wins + draws + losses
        }