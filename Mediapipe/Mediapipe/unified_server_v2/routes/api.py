#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API routes for Raspberry Pi client
Authentication: API Key in header X-API-Key
"""
from flask import Blueprint, request, jsonify
from functools import wraps
from database.models import db, User, ConversationHistory
from datetime import datetime
import sys
import os
import re 
DEFAULT_BEAM_WIDTH = int(os.environ.get("TRIGRAM_BEAM_WIDTH", "3"))
MAX_CANDS_PER_WORD = int(os.environ.get("TRIGRAM_MAX_CANDS_PER_WORD", "0"))

# Add parent directory to import accent model utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

api_bp = Blueprint('api', __name__, url_prefix='/api')


# Vietnamese N-gram text processing
try:
    from utils.ngram_processor import (
        process_text_with_ngram,
        NGRAM_MODEL_LOADED
    )
    print(f"✓ N-gram processor imported, loaded: {NGRAM_MODEL_LOADED}")
except Exception as e:
    NGRAM_MODEL_LOADED = False
    print(f"⚠ N-gram processor not loaded: {e}")
    
    # Fallback function
    def process_text_with_ngram(text):
        return text


def require_api_key(f):
    """Decorator to require API key authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        
        user = User.query.filter_by(api_key=api_key).first()
        
        if not user:
            return jsonify({'error': 'Invalid API key'}), 401
        
        if not user.is_active:
            return jsonify({'error': 'Account deactivated'}), 403
        
        # Pass user to the route
        kwargs['current_user'] = user
        return f(*args, **kwargs)
    
    return decorated_function


@api_bp.route('/status')
def status():
    """API status check (no authentication required)"""
    from datetime import timedelta
    vietnam_time = datetime.utcnow() + timedelta(hours=7)
    return jsonify({
        'status': 'ok',
        'version': '2.0',
        'processor': 'ngram',
        'ngram_model': 'loaded' if NGRAM_MODEL_LOADED else 'not loaded',
        'timestamp': vietnam_time.isoformat(),
        'timezone': 'UTC+7 (Vietnam)'
    })


@api_bp.route('/sign', methods=['POST'])
@require_api_key
def upload_sign(current_user):
    """
    Receive sign language text from Raspberry Pi
    Expected JSON: {"text": "xin chao"}
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        raw_text = data['text'].strip()
        
        if not raw_text:
            return jsonify({'error': 'Empty text'}), 400
        
        # Process with N-gram model
        processed_text = process_text_with_ngram(raw_text)
        
        # Save to database
        conversation = ConversationHistory(
            user_id=current_user.id,
            input_type='sign',
            raw_text=raw_text,
            processed_text=processed_text,
            device_info=request.user_agent.string
        )
        db.session.add(conversation)
        db.session.commit()
        
        return jsonify({
            'status': 'success',
            'type': 'sign',
            'text': raw_text,
            'processed': processed_text,
            'id': conversation.id
        }), 200
    
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@api_bp.route('/speech', methods=['POST'])
@require_api_key
def upload_speech(current_user):
    """
    Receive speech text from Raspberry Pi
    Expected: file upload or JSON with text
    """
    try:
        # Try file upload first
        if 'file' in request.files:
            file = request.files['file']
            content = file.read().decode('utf-8')
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            
            if not lines:
                return jsonify({'error': 'Empty file'}), 400
            
            text = lines[-1]  # Get latest line
        
        # Try JSON
        elif request.is_json:
            data = request.get_json()
            text = data.get('text', '').strip()
            
            if not text:
                return jsonify({'error': 'No text provided'}), 400
        
        else:
            return jsonify({'error': 'Invalid request format'}), 400
        
        # Save to database
        conversation = ConversationHistory(
            user_id=current_user.id,
            input_type='speech',
            raw_text=text,
            processed_text=text,  # Speech already has accents
            device_info=request.user_agent.string
        )
        db.session.add(conversation)
        db.session.commit()
        
        return jsonify({
            'status': 'success',
            'type': 'speech',
            'text': text,
            'processed': text,
            'id': conversation.id
        }), 200
    
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@api_bp.route('/history')
@require_api_key
def get_history(current_user):
    """Get conversation history"""
    limit = request.args.get('limit', 50, type=int)
    input_type = request.args.get('type', 'all')
    
    query = ConversationHistory.query.filter_by(user_id=current_user.id)
    
    if input_type != 'all':
        query = query.filter_by(input_type=input_type)
    
    conversations = query.order_by(ConversationHistory.created_at.desc())\
        .limit(limit)\
        .all()
    
    return jsonify({
        'status': 'success',
        'total': len(conversations),
        'conversations': [conv.to_dict() for conv in conversations]
    })

