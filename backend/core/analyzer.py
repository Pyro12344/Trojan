import numpy as np
import pandas as pd
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class MatchAnalyzer:
    """Analyse les matchs et extrait les features"""
    
    def __init__(self, data_collector):
        self.collector = data_collector
    
    def extract_features(self, match):
        """Extrait les features d'un match"""
        try:
            home_team_id = match['teams']['home']['id']
            away_team_id = match['teams']['away']['id']
            league_id = match['league']['id']
            season = match['league']['season']
            
            # Forme des équipes
            home_form = self.collector.get_team_form(home_team_id, last_n=5)
            away_form = self.collector.get_team_form(away_team_id, last_n=5)
            
            # Statistiques des équipes
            home_stats = self._get_team_stats_features(home_team_id, season, league_id)
            away_stats = self._get_team_stats_features(away_team_id, season, league_id)
            
            # Head to head
            h2h_features = self._get_h2h_features(home_team_id, away_team_id)
            
            # Classement
            standings_features = self._get_standings_features(home_team_id, away_team_id, league_id, season)
            
            features = {
                # Forme
                'home_form_points': home_form['points'],
                'away_form_points': away_form['points'],
                'home_form_wins': home_form['wins'],
                'away_form_wins': away_form['wins'],
                'home_form_draws': home_form['draws'],
                'away_form_draws': away_form['draws'],
                'home_form_losses': home_form['losses'],
                'away_form_losses': away_form['losses'],
                
                # Statistiques équipe domicile
                'home_goals_avg': home_stats.get('goals_avg', 0),
                'home_goals_against_avg': home_stats.get('goals_against_avg', 0),
                'home_win_rate': home_stats.get('win_rate', 0),
                'home_clean_sheets_rate': home_stats.get('clean_sheets_rate', 0),
                
                # Statistiques équipe extérieur
                'away_goals_avg': away_stats.get('goals_avg', 0),
                'away_goals_against_avg': away_stats.get('goals_against_avg', 0),
                'away_win_rate': away_stats.get('win_rate', 0),
                'away_clean_sheets_rate': away_stats.get('clean_sheets_rate', 0),
                
                # Head to head
                'h2h_home_wins': h2h_features.get('home_wins', 0),
                'h2h_away_wins': h2h_features.get('away_wins', 0),
                'h2h_draws': h2h_features.get('draws', 0),
                'h2h_total_goals_avg': h2h_features.get('total_goals_avg', 0),
                
                # Classement
                'home_position': standings_features.get('home_position', 10),
                'away_position': standings_features.get('away_position', 10),
                'position_diff': standings_features.get('position_diff', 0),
                'home_points': standings_features.get('home_points', 0),
                'away_points': standings_features.get('away_points', 0),
                
                # Contexte
                'is_home': 1,
                'league_id': league_id,
            }
            
            return features
        
        except Exception as e:
            logger.error(f"Error extracting features: {str(e)}")
            return self._get_default_features()
    
    def _get_team_stats_features(self, team_id, season, league_id):
        """Extrait les statistiques d'une équipe"""
        try:
            stats = self.collector.get_team_statistics(team_id, season)
            
            if not stats or 'fixtures' not in stats:
                return {}
            
            fixtures = stats['fixtures']
            goals = stats.get('goals', {}).get('for', {})
            
            played = fixtures.get('played', {}).get('total', 0)
            wins = fixtures.get('wins', {}).get('total', 0)
            
            if played == 0:
                return {}
            
            return {
                'goals_avg': goals.get('average', {}).get('total', 0) or 0,
                'goals_against_avg': stats.get('goals', {}).get('against', {}).get('average', {}).get('total', 0) or 0,
                'win_rate': wins / played if played > 0 else 0,
                'clean_sheets_rate': stats.get('clean_sheet', {}).get('total', 0) / played if played > 0 else 0,
            }
        
        except Exception as e:
            logger.error(f"Error getting team stats: {str(e)}")
            return {}
    
    def _get_h2h_features(self, team1_id, team2_id):
        """Analyse les confrontations directes"""
        try:
            h2h_matches = self.collector.get_head_to_head(team1_id, team2_id, last=10)
            
            if not h2h_matches:
                return {}
            
            home_wins = away_wins = draws = 0
            total_goals = 0
            
            for match in h2h_matches:
                if match['fixture']['status']['short'] != 'FT':
                    continue
                
                home_id = match['teams']['home']['id']
                home_goals = match['goals']['home']
                away_goals = match['goals']['away']
                
                total_goals += home_goals + away_goals
                
                if home_goals > away_goals:
                    if home_id == team1_id:
                        home_wins += 1
                    else:
                        away_wins += 1
                elif away_goals > home_goals:
                    if home_id == team1_id:
                        away_wins += 1
                    else:
                        home_wins += 1
                else:
                    draws += 1
            
            total_matches = home_wins + away_wins + draws
            
            return {
                'home_wins': home_wins,
                'away_wins': away_wins,
                'draws': draws,
                'total_goals_avg': total_goals / total_matches if total_matches > 0 else 0,
            }
        
        except Exception as e:
            logger.error(f"Error getting h2h: {str(e)}")
            return {}
    
    def _get_standings_features(self, home_team_id, away_team_id, league_id, season):
        """Extrait les features du classement"""
        try:
            standings = self.collector.get_league_standings(league_id, season)
            
            if not standings:
                return {}
            
            home_position = away_position = None
            home_points = away_points = 0
            
            for standing in standings[0]['league']['standings'][0]:
                team_id = standing['team']['id']
                
                if team_id == home_team_id:
                    home_position = standing['rank']
                    home_points = standing['points']
                elif team_id == away_team_id:
                    away_position = standing['rank']
                    away_points = standing['points']
            
            if home_position and away_position:
                return {
                    'home_position': home_position,
                    'away_position': away_position,
                    'position_diff': home_position - away_position,
                    'home_points': home_points,
                    'away_points': away_points,
                }
            
            return {}
        
        except Exception as e:
            logger.error(f"Error getting standings: {str(e)}")
            return {}
    
    def _get_default_features(self):
        """Retourne des features par défaut"""
        return {
            'home_form_points': 5, 'away_form_points': 5,
            'home_form_wins': 1, 'away_form_wins': 1,
            'home_form_draws': 2, 'away_form_draws': 2,
            'home_form_losses': 2, 'away_form_losses': 2,
            'home_goals_avg': 1.5, 'away_goals_avg': 1.5,
            'home_goals_against_avg': 1.5, 'away_goals_against_avg': 1.5,
            'home_win_rate': 0.4, 'away_win_rate': 0.4,
            'home_clean_sheets_rate': 0.3, 'away_clean_sheets_rate': 0.3,
            'h2h_home_wins': 3, 'h2h_away_wins': 3, 'h2h_draws': 4,
            'h2h_total_goals_avg': 2.5,
            'home_position': 10, 'away_position': 10,
            'position_diff': 0, 'home_points': 30, 'away_points': 30,
            'is_home': 1, 'league_id': 61,
        }