import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import math
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import os
import tempfile
from datetime import datetime
import json
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Tuple, Optional

# =============================================================================
# CONFIGURATION DE LA PAGE ET INITIALISATION
# =============================================================================

st.set_page_config(
    page_title="Analyse Posturale RULA - Édition Professionnelle",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé pour une interface professionnelle
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #2e86ab;
        padding-bottom: 0.5rem;
    }
    .risk-low {
        background-color: #28a745;
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .risk-medium {
        background-color: #ffc107;
        color: black;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .risk-high {
        background-color: #fd7e14;
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .risk-critical {
        background-color: #dc3545;
        color: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #2e86ab;
        margin: 10px 0;
    }
    .recommendation-box {
        background-color: #e8f4fd;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #2e86ab;
        margin: 15px 0;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# CLASSES ET FONCTIONS DE BASE
# =============================================================================

class RULAAnalyzer:
    """Classe principale pour l'analyse RULA avec méthodes avancées"""
    
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,  # Modèle haute précision
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
    def calculate_angle_3d(self, a, b, c):
        """Calcul d'angle en 3D avec protection contre division par zéro"""
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        c = np.array(c, dtype=float)
        
        ba = a - b
        bc = c - b
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba == 0 or norm_bc == 0:
            return 0.0
        cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = float(np.degrees(np.arccos(cosine_angle)))
        return angle
    
    def calculate_angle_2d(self, a, b, c):
        """Calcul d'angle en 2D pour l'affichage"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle

class RULATables:
    """Gestionnaire des tables RULA avec validation"""
    
    def __init__(self):
        self.table_a = self._create_table_a()
        self.table_b = self._create_table_b()
        self.table_c = self._create_table_c()
        
    def _create_table_a(self):
        """Table A: Bras et avant-bras"""
        table = np.zeros((4, 6, 3, 2), dtype=int)
        
        # Wrist = 1
        table[0, 0, 0, 0] = 1; table[0, 0, 0, 1] = 2
        table[0, 0, 1, 0] = 2; table[0, 0, 1, 1] = 2
        table[0, 0, 2, 0] = 2; table[0, 0, 2, 1] = 3
        
        table[0, 1, 0, 0] = 2; table[0, 1, 0, 1] = 3
        table[0, 1, 1, 0] = 3; table[0, 1, 1, 1] = 3
        table[0, 1, 2, 0] = 3; table[0, 1, 2, 1] = 4
        
        table[0, 2, 0, 0] = 3; table[0, 2, 0, 1] = 3
        table[0, 2, 1, 0] = 4; table[0, 2, 1, 1] = 4
        table[0, 2, 2, 0] = 4; table[0, 2, 2, 1] = 4
        
        # Wrist = 2
        table[1, 0, 0, 0] = 2; table[1, 0, 0, 1] = 2
        table[1, 0, 1, 0] = 2; table[1, 0, 1, 1] = 2
        table[1, 0, 2, 0] = 3; table[1, 0, 2, 1] = 3
        
        table[1, 1, 0, 0] = 3; table[1, 1, 0, 1] = 3
        table[1, 1, 1, 0] = 3; table[1, 1, 1, 1] = 3
        table[1, 1, 2, 0] = 4; table[1, 1, 2, 1] = 4
        
        table[1, 2, 0, 0] = 4; table[1, 2, 0, 1] = 4
        table[1, 2, 1, 0] = 4; table[1, 2, 1, 1] = 4
        table[1, 2, 2, 0] = 5; table[1, 2, 2, 1] = 5
        
        # Wrist = 3
        table[2, 0, 0, 0] = 3; table[2, 0, 0, 1] = 3
        table[2, 0, 1, 0] = 3; table[2, 0, 1, 1] = 3
        table[2, 0, 2, 0] = 4; table[2, 0, 2, 1] = 4
        
        table[2, 1, 0, 0] = 4; table[2, 1, 0, 1] = 4
        table[2, 1, 1, 0] = 4; table[2, 1, 1, 1] = 4
        table[2, 1, 2, 0] = 5; table[2, 1, 2, 1] = 5
        
        table[2, 2, 0, 0] = 5; table[2, 2, 0, 1] = 5
        table[2, 2, 1, 0] = 5; table[2, 2, 1, 1] = 5
        table[2, 2, 2, 0] = 6; table[2, 2, 2, 1] = 6
        
        # Wrist = 4
        table[3, 0, 0, 0] = 4; table[3, 0, 0, 1] = 4
        table[3, 0, 1, 0] = 4; table[3, 0, 1, 1] = 4
        table[3, 0, 2, 0] = 5; table[3, 0, 2, 1] = 5
        
        table[3, 1, 0, 0] = 5; table[3, 1, 0, 1] = 5
        table[3, 1, 1, 0] = 5; table[3, 1, 1, 1] = 5
        table[3, 1, 2, 0] = 6; table[3, 1, 2, 1] = 6
        
        table[3, 2, 0, 0] = 6; table[3, 2, 0, 1] = 6
        table[3, 2, 1, 0] = 6; table[3, 2, 1, 1] = 6
        table[3, 2, 2, 0] = 7; table[3, 2, 2, 1] = 7
        
        return table

    def _create_table_b(self):
        """Table B: Cou, tronc et jambes"""
        table = np.zeros((6, 6, 2), dtype=int)
        
        # Trunk = 1
        table[0, 0, 0] = 1; table[0, 0, 1] = 3
        table[0, 1, 0] = 2; table[0, 1, 1] = 3
        table[0, 2, 0] = 3; table[0, 2, 1] = 4
        table[0, 3, 0] = 5; table[0, 3, 1] = 6
        table[0, 4, 0] = 7; table[0, 4, 1] = 7
        table[0, 5, 0] = 8; table[0, 5, 1] = 8
        
        # Trunk = 2
        table[1, 0, 0] = 2; table[1, 0, 1] = 3
        table[1, 1, 0] = 2; table[1, 1, 1] = 3
        table[1, 2, 0] = 3; table[1, 2, 1] = 4
        table[1, 3, 0] = 5; table[1, 3, 1] = 6
        table[1, 4, 0] = 7; table[1, 4, 1] = 7
        table[1, 5, 0] = 8; table[1, 5, 1] = 8
        
        # Trunk = 3
        table[2, 0, 0] = 3; table[2, 0, 1] = 4
        table[2, 1, 0] = 3; table[2, 1, 1] = 4
        table[2, 2, 0] = 4; table[2, 2, 1] = 5
        table[2, 3, 0] = 6; table[2, 3, 1] = 7
        table[2, 4, 0] = 7; table[2, 4, 1] = 8
        table[2, 5, 0] = 8; table[2, 5, 1] = 9
        
        # Trunk = 4
        table[3, 0, 0] = 5; table[3, 0, 1] = 6
        table[3, 1, 0] = 5; table[3, 1, 1] = 6
        table[3, 2, 0] = 6; table[3, 2, 1] = 7
        table[3, 3, 0] = 7; table[3, 3, 1] = 8
        table[3, 4, 0] = 8; table[3, 4, 1] = 9
        table[3, 5, 0] = 9; table[3, 5, 1] = 9
        
        # Trunk = 5
        table[4, 0, 0] = 7; table[4, 0, 1] = 7
        table[4, 1, 0] = 7; table[4, 1, 1] = 7
        table[4, 2, 0] = 7; table[4, 2, 1] = 8
        table[4, 3, 0] = 8; table[4, 3, 1] = 9
        table[4, 4, 0] = 9; table[4, 4, 1] = 9
        table[4, 5, 0] = 9; table[4, 5, 1] = 9
        
        # Trunk = 6
        table[5, 0, 0] = 8; table[5, 0, 1] = 8
        table[5, 1, 0] = 8; table[5, 1, 1] = 8
        table[5, 2, 0] = 8; table[5, 2, 1] = 9
        table[5, 3, 0] = 9; table[5, 3, 1] = 9
        table[5, 4, 0] = 9; table[5, 4, 1] = 9
        table[5, 5, 0] = 9; table[5, 5, 1] = 9
        
        return table

    def _create_table_c(self):
        """Table C: Score final"""
        table = np.zeros((8, 7), dtype=int)
        
        table[0, 0] = 1; table[0, 1] = 2; table[0, 2] = 3; table[0, 3] = 3
        table[0, 4] = 4; table[0, 5] = 5; table[0, 6] = 5
        
        table[1, 0] = 2; table[1, 1] = 2; table[1, 2] = 3; table[1, 3] = 4
        table[1, 4] = 4; table[1, 5] = 5; table[1, 6] = 5
        
        table[2, 0] = 3; table[2, 1] = 3; table[2, 2] = 3; table[2, 3] = 4
        table[2, 4] = 4; table[2, 5] = 5; table[2, 6] = 6
        
        table[3, 0] = 3; table[3, 1] = 3; table[3, 2] = 3; table[3, 3] = 4
        table[3, 4] = 5; table[3, 5] = 6; table[3, 6] = 6
        
        table[4, 0] = 4; table[4, 1] = 4; table[4, 2] = 4; table[4, 3] = 5
        table[4, 4] = 6; table[4, 5] = 7; table[4, 6] = 7
        
        table[5, 0] = 4; table[5, 1] = 4; table[5, 2] = 5; table[5, 3] = 6
        table[5, 4] = 6; table[5, 5] = 7; table[5, 6] = 7
        
        table[6, 0] = 5; table[6, 1] = 5; table[6, 2] = 6; table[6, 3] = 6
        table[6, 4] = 7; table[6, 5] = 7; table[6, 6] = 7
        
        table[7, 0] = 5; table[7, 1] = 5; table[7, 2] = 6; table[7, 3] = 7
        table[7, 4] = 7; table[7, 5] = 7; table[7, 6] = 7
        
        return table

# =============================================================================
# FONCTIONS D'ANALYSE AMÉLIORÉES
# =============================================================================

def get_shoulder_score_improved(angle, is_raised=False, is_abducted=False):
    """Score d'épaule amélioré avec facteurs supplémentaires"""
    base_score = 1
    
    if 0 <= angle <= 20:
        base_score = 1
    elif 20 < angle <= 45:
        base_score = 2
    elif 45 < angle <= 90:
        base_score = 3
    elif angle > 90:
        base_score = 4
    
    # Ajustements selon la méthode RULA
    if is_raised:
        base_score += 1
    if is_abducted:
        base_score += 1
        
    return min(base_score, 6)  # Limiter à 6

def get_elbow_score_improved(angle, is_forearm_midline=False):
    """Score de coude amélioré"""
    if 60 <= angle <= 100:
        base_score = 1
    elif (100 < angle <= 120) or (30 <= angle < 60):
        base_score = 2
    else:
        base_score = 3
    
    # Avant-bras au-delà de la ligne médiane
    if is_forearm_midline:
        base_score += 1
        
    return min(base_score, 3)

def get_wrist_score_improved(angle, is_twisted=False, is_deviated=False):
    """Score de poignet amélioré"""
    if -15 <= angle <= 15:
        base_score = 1
    elif (-30 <= angle < -15) or (15 < angle <= 30):
        base_score = 2
    else:
        base_score = 3
    
    # Torsion ou déviation
    if is_twisted:
        base_score += 1
    if is_deviated:
        base_score += 1
        
    return min(base_score, 4)

def get_neck_score_improved(angle, is_twisted=False, is_side_bent=False):
    """Score de cou amélioré"""
    if 0 <= angle <= 10:
        base_score = 1
    elif 10 < angle <= 20:
        base_score = 2
    elif angle > 20:
        base_score = 3
    else:  # Flexion vers l'avant excessive
        base_score = 4
    
    # Torsion ou flexion latérale
    if is_twisted:
        base_score += 1
    if is_side_bent:
        base_score += 1
        
    return min(base_score, 6)

def get_trunk_score_improved(angle, is_twisted=False, is_side_bent=False):
    """Score de tronc amélioré"""
    if 0 <= angle <= 10:
        base_score = 1
    elif 10 < angle <= 20:
        base_score = 2
    elif 20 < angle <= 60:
        base_score = 3
    elif angle > 60:
        base_score = 4
    else:  # Extension
        base_score = 2
    
    # Torsion ou flexion latérale
    if is_twisted:
        base_score += 1
    if is_side_bent:
        base_score += 1
        
    return min(base_score, 6)

def get_legs_score_improved(is_balanced=True, is_supported=True):
    """Score des jambes amélioré"""
    if is_balanced and is_supported:
        return 1
    elif not is_balanced or not is_supported:
        return 2
    else:
        return 1

# =============================================================================
# FONCTIONS DE CALCUL RULA COMPLET
# =============================================================================

def calculate_complete_rula_score(analyzer_results, user_params, rula_tables):
    """Calcul complet du score RULA selon la méthode officielle"""
    
    # Extraction des résultats de l'analyseur
    shoulder_angle = analyzer_results.get('shoulder_angle', 0)
    elbow_angle = analyzer_results.get('elbow_angle', 0)
    wrist_angle = analyzer_results.get('wrist_angle', 0)
    neck_angle = analyzer_results.get('neck_angle', 0)
    trunk_angle = analyzer_results.get('trunk_angle', 0)
    
    # Scores de base améliorés
    shoulder_score = get_shoulder_score_improved(
        shoulder_angle,
        user_params.get('shoulder_raised', False),
        user_params.get('shoulder_abducted', False)
    )
    
    elbow_score = get_elbow_score_improved(
        elbow_angle,
        user_params.get('forearm_midline', False)
    )
    
    wrist_score = get_wrist_score_improved(
        wrist_angle,
        user_params.get('wrist_twisted', False),
        user_params.get('wrist_deviated', False)
    )
    
    neck_score = get_neck_score_improved(
        neck_angle,
        user_params.get('neck_twisted', False),
        user_params.get('neck_side_bent', False)
    )
    
    trunk_score = get_trunk_score_improved(
        trunk_angle,
        user_params.get('trunk_twisted', False),
        user_params.get('trunk_side_bent', False)
    )
    
    legs_score = get_legs_score_improved(
        user_params.get('legs_balanced', True),
        user_params.get('legs_supported', True)
    )
    
    # Score Groupe A (Table A)
    wrist_twist_score = 1 if not user_params.get('wrist_twisted', False) else 2
    posture_a_score = get_posture_a_score(
        shoulder_score, elbow_score, wrist_score, wrist_twist_score, rula_tables.table_a
    )
    
    # Score Groupe B (Table B)
    posture_b_score = get_posture_b_score(
        neck_score, trunk_score, legs_score, rula_tables.table_b
    )
    
    # Facteurs d'ajustement
    muscle_use_a = user_params.get('muscle_use_score_a', 0)
    muscle_use_b = user_params.get('muscle_use_score_b', 0)
    force_load_a = user_params.get('force_load_score_a', 0)
    force_load_b = user_params.get('force_load_score_b', 0)
    
    # Score final (Table C)
    final_score = get_final_rula_score(
        posture_a_score, posture_b_score,
        muscle_use_a, muscle_use_b,
        force_load_a, force_load_b,
        rula_tables.table_c
    )
    
    return {
        'scores': {
            'shoulder': shoulder_score,
            'elbow': elbow_score,
            'wrist': wrist_score,
            'neck': neck_score,
            'trunk': trunk_score,
            'legs': legs_score,
            'posture_a': posture_a_score,
            'posture_b': posture_b_score,
            'final': final_score
        },
        'angles': {
            'shoulder': shoulder_angle,
            'elbow': elbow_angle,
            'wrist': wrist_angle,
            'neck': neck_angle,
            'trunk': trunk_angle
        },
        'adjustments': {
            'muscle_use_a': muscle_use_a,
            'muscle_use_b': muscle_use_b,
            'force_load_a': force_load_a,
            'force_load_b': force_load_b
        }
    }

def get_posture_a_score(shoulder_score, elbow_score, wrist_score, wrist_twist, table_a):
    """Score du groupe A avec gestion d'erreur"""
    try:
        wrist_idx = min(max(wrist_score - 1, 0), 3)
        shoulder_idx = min(max(shoulder_score - 1, 0), 5)
        elbow_idx = min(max(elbow_score - 1, 0), 2)
        twist_idx = min(max(wrist_twist - 1, 0), 1)
        
        return table_a[wrist_idx, shoulder_idx, elbow_idx, twist_idx]
    except Exception as e:
        st.warning(f"Erreur Table A: {e}")
        return max(shoulder_score, elbow_score, wrist_score)

def get_posture_b_score(neck_score, trunk_score, legs_score, table_b):
    """Score du groupe B avec gestion d'erreur"""
    try:
        neck_idx = min(max(neck_score - 1, 0), 5)
        trunk_idx = min(max(trunk_score - 1, 0), 5)
        legs_idx = min(max(legs_score - 1, 0), 1)
        
        return table_b[trunk_idx, neck_idx, legs_idx]
    except Exception as e:
        st.warning(f"Erreur Table B: {e}")
        return max(neck_score, trunk_score, legs_score)

def get_final_rula_score(posture_a_score, posture_b_score, 
                        muscle_use_score_a, muscle_use_score_b,
                        force_load_score_a, force_load_score_b, table_c):
    """Score final avec gestion d'erreur (fallback sûr)"""
    try:
        score_a = posture_a_score + muscle_use_score_a + force_load_score_a
        score_b = posture_b_score + muscle_use_score_b + force_load_score_b
        
        score_a_idx = min(max(score_a - 1, 0), table_c.shape[0]-1)
        score_b_idx = min(max(score_b - 1, 0), table_c.shape[1]-1)
        
        return int(table_c[score_a_idx, score_b_idx])
    except Exception as e:
        st.warning(f"Erreur Table C: {e}")
        # fallback sûr : renvoyer la valeur agrégée maximale (non indexée)
        try:
            fallback = int(max(
                posture_a_score + muscle_use_score_a + force_load_score_a,
                posture_b_score + muscle_use_score_b + force_load_score_b
            ))
            return fallback
        except Exception:
            return 0

# =============================================================================
# FONCTIONS DE VISUALISATION AVANCÉES
# =============================================================================

def create_posture_radar_chart(scores):
    """Création d'un radar chart pour visualiser les scores"""
    categories = ['Épaule', 'Coude', 'Poignet', 'Cou', 'Tronc', 'Jambes']
    values = [
        scores['shoulder'],
        scores['elbow'], 
        scores['wrist'],
        scores['neck'],
        scores['trunk'],
        scores['legs']
    ]
    
    fig = go.Figure(data=go.Scatterpolar(
        r=values + [values[0]],  # Fermer le cercle
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(46, 134, 171, 0.3)',
        line=dict(color='rgb(46, 134, 171)'),
        name="Scores posturaux"
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 6]
            )),
        showlegend=False,
        title="Analyse Posturale - Diagramme Radar",
        title_x=0.5
    )
    
    return fig

def create_risk_gauge(final_score):
    """Création d'un gauge pour le risque"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = final_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "NIVEAU DE RISQUE RULA"},
        delta = {'reference': 2, 'increasing': {'color': "red"}},
        gauge = {
            'axis': {'range': [None, 10], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 2], 'color': 'green'},
                {'range': [2, 4], 'color': 'yellow'},
                {'range': [4, 6], 'color': 'orange'},
                {'range': [6, 10], 'color': 'red'}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': final_score}}))
    
    fig.update_layout(height=300)
    return fig

# =============================================================================
# FONCTION D'ANALYSE D'IMAGE AMÉLIORÉE
# =============================================================================

def analyze_image_advanced(image, analyzer):
    """Analyse d'image avancée avec MediaPipe"""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, _ = image.shape
    
    results = analyzer.pose.process(image_rgb)
    annotated_image = image.copy()
    
    if results.pose_landmarks:
        # Dessiner les landmarks avec style amélioré
        analyzer.mp_drawing.draw_landmarks(
            annotated_image,
            results.pose_landmarks,
            analyzer.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=analyzer.mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=3, circle_radius=4),
            connection_drawing_spec=analyzer.mp_drawing.DrawingSpec(
                color=(255, 0, 0), thickness=2, circle_radius=2)
        )
        
        landmarks = results.pose_landmarks.landmark
        
        # Extraction des points avec gestion d'erreur
        try:
            # Points pour l'analyse du haut du corps
            right_shoulder = [landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                            landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value].y * h]
            right_elbow = [landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ELBOW.value].x * w,
                          landmarks[mp.solutions.pose.PoseLandmark.RIGHT_ELBOW.value].y * h]
            right_wrist = [landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST.value].x * w,
                          landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST.value].y * h]
            right_hip = [landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP.value].x * w,
                        landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP.value].y * h]
            
            left_shoulder = [landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value].x * w,
                           landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value].y * h]
            left_hip = [landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP.value].x * w,
                       landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP.value].y * h]
            
            nose = [landmarks[mp.solutions.pose.PoseLandmark.NOSE.value].x * w,
                   landmarks[mp.solutions.pose.PoseLandmark.NOSE.value].y * h]
            left_ear = [landmarks[mp.solutions.pose.PoseLandmark.LEFT_EAR.value].x * w,
                       landmarks[mp.solutions.pose.PoseLandmark.LEFT_EAR.value].y * h]
            right_ear = [landmarks[mp.solutions.pose.PoseLandmark.RIGHT_EAR.value].x * w,
                        landmarks[mp.solutions.pose.PoseLandmark.RIGHT_EAR.value].y * h]
            
            # Points médians
            ear_mid = [(left_ear[0] + right_ear[0])/2, (left_ear[1] + right_ear[1])/2]
            shoulder_mid = [(left_shoulder[0] + right_shoulder[0])/2, (left_shoulder[1] + right_shoulder[1])/2]
            hip_mid = [(left_hip[0] + right_hip[0])/2, (left_hip[1] + right_hip[1])/2]
            
            # Calcul des angles
            shoulder_angle = analyzer.calculate_angle_2d(right_hip, right_shoulder, right_elbow)
            elbow_angle = 180 - analyzer.calculate_angle_2d(right_shoulder, right_elbow, right_wrist)
            
            # Calcul de l'angle du poignet (approximation)
            wrist_angle = 90  # Valeur par défaut
            if hasattr(mp.solutions.pose.PoseLandmark, 'RIGHT_INDEX'):
                right_index = [landmarks[mp.solutions.pose.PoseLandmark.RIGHT_INDEX.value].x * w,
                             landmarks[mp.solutions.pose.PoseLandmark.RIGHT_INDEX.value].y * h]
                wrist_angle = analyzer.calculate_angle_2d(right_elbow, right_wrist, right_index)
                wrist_angle = abs(wrist_angle - 180)
            
            # Angles du cou et du tronc
            trunk_vector = [shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1]]
            trunk_extended = [shoulder_mid[0] + trunk_vector[0], shoulder_mid[1] + trunk_vector[1]]
            
            vertical_point = [hip_mid[0], hip_mid[1] - 100]
            trunk_angle = analyzer.calculate_angle_2d(vertical_point, hip_mid, shoulder_mid)
            neck_angle = analyzer.calculate_angle_2d(trunk_extended, shoulder_mid, ear_mid)
            
            # Dessiner les angles sur l'image
            draw_angle_lines(annotated_image, right_hip, right_shoulder, right_elbow, shoulder_angle, (255, 0, 0))
            draw_angle_lines(annotated_image, right_shoulder, right_elbow, right_wrist, elbow_angle, (0, 255, 0))
            draw_angle_lines(annotated_image, hip_mid, shoulder_mid, ear_mid, neck_angle, (0, 0, 255))
            draw_angle_lines(annotated_image, vertical_point, hip_mid, shoulder_mid, trunk_angle, (255, 255, 0))
            
            return annotated_image, {
                'shoulder_angle': shoulder_angle,
                'elbow_angle': elbow_angle,
                'wrist_angle': wrist_angle,
                'neck_angle': neck_angle,
                'trunk_angle': trunk_angle,
                'landmarks_detected': True
            }
            
        except Exception as e:
            st.error(f"Erreur lors de l'analyse des points: {e}")
            return annotated_image, None
            
    else:
        return annotated_image, None

def draw_angle_lines(image, point1, point2, point3, angle, color):
    """Dessiner les lignes d'angle sur l'image"""
    cv2.line(image, 
             (int(point1[0]), int(point1[1])), 
             (int(point2[0]), int(point2[1])), 
             color, 3)
    cv2.line(image, 
             (int(point2[0]), int(point2[1])), 
             (int(point3[0]), int(point3[1])), 
             color, 3)
    
    # Afficher l'angle
    cv2.putText(image, f"{angle:.1f}°", 
                (int(point2[0]) + 10, int(point2[1])), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# =============================================================================
# INTERFACE UTILISATEUR STREAMLIT
# =============================================================================

def main():
    # En-tête principal
    st.markdown('<div class="main-header">🔬 Analyse Posturale RULA - Édition Professionnelle</div>', 
                unsafe_allow_html=True)
    
    # Initialisation des composants
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = RULAAnalyzer()
    if 'rula_tables' not in st.session_state:
        st.session_state.rula_tables = RULATables()
    if 'analysis_history' not in st.session_state:
        st.session_state.analysis_history = []
    
    # Sidebar - Contrôles principaux
    st.sidebar.markdown("## 🎛️ Panneau de Configuration")
    
    with st.sidebar.expander("📸 Source d'Image", expanded=True):
        upload_method = st.radio(
            "Méthode d'acquisition:",
            ["Charger une image", "Utiliser la webcam"],
            index=0
        )
    
    # Les paramètres suivants sont appliqués par défaut et ne sont plus affichés
    # (valeurs par défaut: True)
    shoulder_raised = True
    shoulder_abducted = True
    forearm_midline = True
    wrist_twisted = True
    wrist_deviated = True

    neck_twisted = True
    neck_side_bent = True
    trunk_twisted = True
    trunk_side_bent = True

    legs_balanced = True
    legs_supported = True
    
    with st.sidebar.expander("📊 Facteurs d'Ajustement", expanded=True):
        st.markdown("**Utilisation Musculaire**")
        muscle_use_type = st.selectbox(
            "Type d'activité musculaire:",
            ["Normale", "Statique >1min", "Répétitive >4x/min"]
        )
        
        st.markdown("**Charge et Force**")
        force_load = st.select_slider(
            "Niveau de force/charge:",
            options=["<2kg intermittent", "2-10kg intermittent", "2-10kg statique", 
                    ">10kg intermittent", ">10kg statique"],
            value="<2kg intermittent"
        )
    
    # Calcul des scores d'ajustement
    muscle_use_score_a = 0
    muscle_use_score_b = 0
    if muscle_use_type == "Statique >1min":
        muscle_use_score_a = 1
        muscle_use_score_b = 1
    elif muscle_use_type == "Répétitive >4x/min":
        muscle_use_score_a = 1
        muscle_use_score_b = 1
    
    force_load_score_a = 0
    force_load_score_b = 0
    if force_load == "2-10kg intermittent":
        force_load_score_a = 1
        force_load_score_b = 1
    elif force_load == "2-10kg statique":
        force_load_score_a = 2
        force_load_score_b = 2
    elif force_load == ">10kg intermittent":
        force_load_score_a = 2
        force_load_score_b = 2
    elif force_load == ">10kg statique":
        force_load_score_a = 3
        force_load_score_b = 3
    
    # Section principale
    st.markdown('<div class="section-header">📷 Analyse d\'Image</div>', unsafe_allow_html=True)
    
    if upload_method == "Charger une image":
        uploaded_file = st.file_uploader(
            "Choisissez une image pour l'analyse RULA:",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Sélectionnez une image claire montrant la posture de profil ou de face"
        )
        
        if uploaded_file is not None:
            # Lecture et traitement de l'image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**🖼️ Image Originale**")
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 
                        use_container_width=True, caption="Image source")
            
            with col2:
                st.markdown("**🔍 Analyse Posturale**")
                with st.spinner("Analyse en cours avec MediaPipe..."):
                    annotated_image, analyzer_results = analyze_image_advanced(
                        image, st.session_state.analyzer
                    )
                
                if annotated_image is not None:
                    st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB),
                            use_container_width=True, caption="Analyse des angles posturaux")
            
            # Analyse RULA si des landmarks sont détectés
            if analyzer_results and analyzer_results.get('landmarks_detected', False):
                # Préparation des paramètres utilisateur
                user_params = {
                    'shoulder_raised': shoulder_raised,
                    'shoulder_abducted': shoulder_abducted,
                    'forearm_midline': forearm_midline,
                    'wrist_twisted': wrist_twisted,
                    'wrist_deviated': wrist_deviated,
                    'neck_twisted': neck_twisted,
                    'neck_side_bent': neck_side_bent,
                    'trunk_twisted': trunk_twisted,
                    'trunk_side_bent': trunk_side_bent,
                    'legs_balanced': legs_balanced,
                    'legs_supported': legs_supported,
                    'muscle_use_score_a': muscle_use_score_a,
                    'muscle_use_score_b': muscle_use_score_b,
                    'force_load_score_a': force_load_score_a,
                    'force_load_score_b': force_load_score_b
                }
                
                # Calcul complet du score RULA
                rula_results = calculate_complete_rula_score(
                    analyzer_results, user_params, st.session_state.rula_tables
                )
                
                # Affichage des résultats
                display_rula_results(rula_results, analyzer_results)
                
                # Sauvegarde dans l'historique
                st.session_state.analysis_history.append({
                    'timestamp': datetime.now(),
                    'results': rula_results,
                    'image_info': uploaded_file.name
                })
                
            else:
                st.error("""
                **❌ Impossible de détecter une posture complète dans l'image.**
                
                Suggestions pour améliorer la détection:
                - Utilisez une image plus claire avec un bon contraste
                - Assurez-vous que la personne est visible en entier
                - Évitez les poses avec des membres cachés
                - Privilégiez les photos de profil ou de 3/4 pour l'analyse posturale
                """)
    
    elif upload_method == "Utiliser la webcam":
        st.warning("""
        **⚠️ Fonctionnalité Webcam en développement**
        
        La capture via webcam sera disponible dans la prochaine version.
        En attendant, veuillez utiliser l'option "Charger une image".
        """)
    
    # Section d'information et d'aide
    with st.expander("📚 Guide Complet de la Méthode RULA", expanded=False):
        display_rula_guide()
    
    # Pied de page
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <strong>🔬 Application d'Analyse Posturale RULA - Édition Professionnelle</strong><br>
        Développé pour la prévention des TMS et l'ergonomie au travail<br>
        © 2024 - Tous droits réservés
    </div>
    """, unsafe_allow_html=True)

def display_rula_results(rula_results, analyzer_results):
    """Affichage professionnel des résultats RULA"""
    
    st.markdown('<div class="section-header">📊 Résultats de l\'Analyse RULA</div>', 
                unsafe_allow_html=True)
    
    scores = rula_results['scores']
    angles = rula_results['angles']
    adjustments = rula_results['adjustments']
    final_score = scores['final']
    
    # Indicateur de risque principal
    st.markdown("### 🎯 Score RULA Final")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        risk_gauge = create_risk_gauge(final_score)
        st.plotly_chart(risk_gauge, use_container_width=True)
    
    # Affichage du niveau de risque
    risk_info = get_risk_info(final_score)
    st.markdown(f"<div class='{risk_info['class']}'>{risk_info['message']}</div>", 
                unsafe_allow_html=True)
    
    # Détails des scores par groupe
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💪 Groupe A - Membres Supérieurs")
        
        st.markdown(f"""
        <div class='metric-card'>
            <strong>Épaule:</strong> {angles['shoulder']:.1f}° → Score: {scores['shoulder']}<br>
            <strong>Coude:</strong> {angles['elbow']:.1f}° → Score: {scores['elbow']}<br>
            <strong>Poignet:</strong> {angles['wrist']:.1f}° → Score: {scores['wrist']}<br>
            <strong>Utilisation musculaire:</strong> +{adjustments['muscle_use_a']}<br>
            <strong>Force/charge:</strong> +{adjustments['force_load_a']}<br>
            <strong>Score Groupe A ajusté:</strong> {scores['posture_a'] + adjustments['muscle_use_a'] + adjustments['force_load_a']}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 🧍 Groupe B - Tronc et Cou")
        
        st.markdown(f"""
        <div class='metric-card'>
            <strong>Cou:</strong> {angles['neck']:.1f}° → Score: {scores['neck']}<br>
            <strong>Tronc:</strong> {angles['trunk']:.1f}° → Score: {scores['trunk']}<br>
            <strong>Jambes:</strong> Score: {scores['legs']}<br>
            <strong>Utilisation musculaire:</strong> +{adjustments['muscle_use_b']}<br>
            <strong>Force/charge:</strong> +{adjustments['force_load_b']}<br>
            <strong>Score Groupe B ajusté:</strong> {scores['posture_b'] + adjustments['muscle_use_b'] + adjustments['force_load_b']}
        </div>
        """, unsafe_allow_html=True)
    
    # Visualisations avancées
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📈 Analyse Posturale Détaillée")
        radar_chart = create_posture_radar_chart(scores)
        st.plotly_chart(radar_chart, use_container_width=True)
    
    with col2:
        st.markdown("#### 📋 Synthèse des Scores")
        
        score_data = {
            'Composant': ['Épaule', 'Coude', 'Poignet', 'Cou', 'Tronc', 'Jambes'],
            'Score': [scores['shoulder'], scores['elbow'], scores['wrist'], 
                     scores['neck'], scores['trunk'], scores['legs']],
            'Angle': [angles['shoulder'], angles['elbow'], angles['wrist'],
                     angles['neck'], angles['trunk'], 'N/A']
        }
        
        df_scores = pd.DataFrame(score_data)
        st.dataframe(df_scores, use_container_width=True, hide_index=True)
    
    # Recommandations détaillées
    display_detailed_recommendations(final_score, scores)

def get_risk_info(final_score):
    """Obtenir les informations de risque basées sur le score final"""
    if final_score <= 2:
        return {
            'class': 'risk-low',
            'message': '✅ RISQUE NÉGLIGEABLE - Posture acceptable'
        }
    elif final_score <= 4:
        return {
            'class': 'risk-medium', 
            'message': '⚠️ RISQUE FAIBLE - Changements à envisager'
        }
    elif final_score <= 6:
        return {
            'class': 'risk-high',
            'message': '🔸 RISQUE MOYEN - Investigations nécessaires'
        }
    else:
        return {
            'class': 'risk-critical',
            'message': '🚨 RISQUE ÉLEVÉ - Intervention immédiate requise'
        }

def display_detailed_recommendations(final_score, scores):
    """Affichage des recommandations détaillées"""
    
    st.markdown('<div class="section-header">💡 Recommandations Ergonomiques</div>', 
                unsafe_allow_html=True)
    
    recommendations = []
    
    if final_score <= 2:
        recommendations.append("""
        <div class='recommendation-box'>
            <h4>✅ Posture Acceptable</h4>
            <ul>
                <li>Maintenir cette posture si elle n'est pas maintenue de manière prolongée</li>
                <li>Penser à faire des pauses régulières</li>
                <li>Surveiller les signes de fatigue musculaire</li>
            </ul>
        </div>
        """)
    
    elif final_score <= 4:
        recommendations.append("""
        <div class='recommendation-box'>
            <h4>⚠️ Améliorations Recommandées</h4>
            <ul>
                <li>Réévaluer la posture et apporter des ajustements mineurs</li>
                <li>Envisager des modifications de l'espace de travail</li>
                <li>Augmenter la fréquence des pauses</li>
                <li>Former le personnel aux bonnes pratiques posturales</li>
            </ul>
        </div>
        """)
    
    elif final_score <= 6:
        recommendations.append("""
        <div class='recommendation-box'>
            <h4>🔸 Changements Nécessaires</h4>
            <ul>
                <li>Réorganisation urgente du poste de travail</li>
                <li>Évaluation par un ergonome professionnel</li>
                <li>Mise en place d'exercices de correction posturale</li>
                <li>Surveillance médicale renforcée</li>
            </ul>
        </div>
        """)
    
    else:
        recommendations.append("""
        <div class='recommendation-box'>
            <h4>🚨 Intervention Immédiate Requise</h4>
            <ul>
                <li>Arrêt immédiat de l'activité dans cette posture</li>
                <li>Consultation médicale urgente</li>
                <li>Réaménagement complet du poste de travail</li>
                <li>Formation intensive à l'ergonomie</li>
                <li>Suivi médical régulier</li>
            </ul>
        </div>
        """)
    
    # Recommandations spécifiques par composant
    specific_recommendations = []
    
    if scores['shoulder'] >= 3:
        specific_recommendations.append("""
        <strong>Épaule:</strong> Ajuster la hauteur de travail, utiliser des appuis-bras, 
        éviter les élévations prolongées.
        """)
    
    if scores['neck'] >= 3:
        specific_recommendations.append("""
        <strong>Cou:</strong> Ajuster la hauteur de l'écran, utiliser des documents supports, 
        maintenir la tête droite.
        """)
    
    if scores['trunk'] >= 3:
        specific_recommendations.append("""
        <strong>Tronc:</strong> Améliorer le support dorsal, ajuster la hauteur du siège, 
        éviter les flexions avant prolongées.
        """)
    
    if specific_recommendations:
        recommendations.append(f"""
        <div class='recommendation-box'>
            <h4>🎯 Recommandations Spécifiques</h4>
            {"<br>".join(specific_recommendations)}
        </div>
        """)
    
    # Affichage de toutes les recommandations
    for rec in recommendations:
        st.markdown(rec, unsafe_allow_html=True)

def display_rula_guide():
    """Guide complet de la méthode RULA"""
    
    st.markdown("""
    ## 📖 Guide Complet de la Méthode RULA
    
    ### Qu'est-ce que la méthode RULA?
    
    La méthode RULA (Rapid Upper Limb Assessment) est un outil d'évaluation ergonomique 
    développé pour analyser les postures de travail qui peuvent contribuer aux troubles 
    musculo-squelettiques (TMS) des membres supérieurs.
    
    ### Étapes de l'Évaluation RULA
    
    1. **Évaluation du Groupe A** (Membres supérieurs)
       - Analyse de la position des bras, avant-bras et poignets
       - Calcul des scores basés sur les angles articulaires
       - Application de la Table A pour le score intermédiaire
    
    2. **Évaluation du Groupe B** (Tronc, cou et jambes)
       - Analyse de la position du tronc, du cou et des jambes
       - Application de la Table B pour le score intermédiaire
    
    3. **Ajustements et Score Final**
       - Prise en compte de l'utilisation musculaire
       - Considération des charges et forces appliquées
       - Application de la Table C pour le score final
    
    ### Interprétation des Scores
    
    | Score | Niveau de Risque | Action Requise |
    |-------|------------------|----------------|
    | 1-2 | Négligeable | Aucune action nécessaire |
    | 3-4 | Faible | Changements à envisager |
    | 5-6 | Moyen | Investigations et changements nécessaires |
    | 7+ | Élevé | Intervention immédiate requise |
    
    ### Avantages de l'Analyse Automatisée
    
    Cette application utilise l'intelligence artificielle (MediaPipe) pour:
    - Détecter automatiquement les points clés du corps
    - Calculer les angles articulaires avec précision
    - Appliquer les tables RULA de manière cohérente
    - Générer des rapports détaillés avec visualisations
    
    ### Limitations et Précautions
    
    - L'analyse automatique doit être validée par un ergonome qualifié
    - La qualité de l'image influence la précision des résultats
    - Les facteurs environnementaux ne sont pas pris en compte
    - L'analyse statique ne remplace pas l'évaluation dynamique
    
    ### Références
    
    - McAtamney, L., & Corlett, E. N. (1993). RULA: a survey method for the 
      investigation of work-related upper limb disorders.
    - Standards internationaux d'ergonomie ISO 11226
    - Guides de bonnes pratiques de l'INRS
    """)

# =============================================================================
# POINT D'ENTRÉE PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"""
        **Une erreur s'est produite lors de l'exécution de l'application:**
        
        {str(e)}
        
        Veuillez rafraîchir la page ou contacter le support technique.
        """)
        # Log de l'erreur pour le débogage
        st.stop()