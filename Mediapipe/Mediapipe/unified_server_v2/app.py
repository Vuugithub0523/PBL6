#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sign Language Recognition Server v2.0
Main Application File
"""
import os
from flask import Flask, render_template, redirect, url_for
from flask_login import LoginManager, current_user
from config import Config
from database.models import db, User

# Import blueprints
from routes.auth import auth_bp
from routes.dashboard import dashboard_bp
from routes.profile import profile_bp
from routes.history import history_bp
from routes.guide import guide_bp
from routes.admin import admin_bp
from routes.api import api_bp

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)

# Initialize extensions
db.init_app(app)
Config.init_app(app)

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'auth.login'
login_manager.login_message = 'Vui lòng đăng nhập để tiếp tục.'
login_manager.login_message_category = 'warning'


@login_manager.user_loader
def load_user(user_id):
    """Load user by ID"""
    return User.query.get(int(user_id))


# Register blueprints
app.register_blueprint(auth_bp)
app.register_blueprint(dashboard_bp)
app.register_blueprint(profile_bp)
app.register_blueprint(history_bp)
app.register_blueprint(guide_bp)
app.register_blueprint(admin_bp)
app.register_blueprint(api_bp)


# Main routes
@app.route('/')
def index():
    """Homepage - redirect to dashboard or login"""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard.index'))
    return redirect(url_for('auth.login'))


@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')


# Error handlers
@app.errorhandler(404)
def not_found(e):
    """404 error handler"""
    return render_template('errors/404.html'), 404


@app.errorhandler(403)
def forbidden(e):
    """403 error handler"""
    return render_template('errors/403.html'), 403


@app.errorhandler(500)
def internal_error(e):
    """500 error handler"""
    db.session.rollback()
    return render_template('errors/500.html'), 500


# Template filters
@app.template_filter('datetime')
def format_datetime(value, format='%d/%m/%Y %H:%M'):
    """Format datetime in templates"""
    if value is None:
        return ""
    return value.strftime(format)


@app.template_filter('timeago')
def timeago_filter(dt):
    """Time ago filter"""
    if not dt:
        return ""
    
    from datetime import datetime
    now = datetime.utcnow()
    diff = now - dt
    
    if diff.days == 0:
        if diff.seconds < 60:
            return "Vừa xong"
        elif diff.seconds < 3600:
            minutes = diff.seconds // 60
            return f"{minutes} phút trước"
        else:
            hours = diff.seconds // 3600
            return f"{hours} giờ trước"
    elif diff.days == 1:
        return "Hôm qua"
    elif diff.days < 7:
        return f"{diff.days} ngày trước"
    else:
        return dt.strftime("%d/%m/%Y %H:%M")


# Context processors
@app.context_processor
def inject_user():
    """Inject current user into all templates"""
    return dict(current_user=current_user)


# CLI commands
@app.cli.command()
def init_db():
    """Initialize database"""
    db.create_all()
    print("✅ Database initialized!")


@app.cli.command()
def create_admin():
    """Create admin account"""
    from database.models import User
    
    username = input("Username: ")
    email = input("Email: ")
    password = input("Password: ")
    
    if User.query.filter_by(username=username).first():
        print("❌ Username already exists!")
        return
    
    admin = User(
        username=username,
        email=email,
        full_name="Administrator",
        is_admin=True,
        is_active=True
    )
    admin.set_password(password)
    admin.generate_api_key()
    
    db.session.add(admin)
    db.session.commit()
    
    print(f"✅ Admin created!")
    print(f"   API Key: {admin.api_key}")


if __name__ == '__main__':
    import socket
    
    # Get server IP
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        server_ip = s.getsockname()[0]
        s.close()
    except:
        server_ip = "localhost"
    
    print("=" * 70)
    print("🚀 SIGN LANGUAGE RECOGNITION SERVER V2.0")
    print("=" * 70)
    print(f" 🌐 Web Interface:  http://{server_ip}:5000")
    print(f" 📱 API Endpoint:   http://{server_ip}:5000/api")
    print(f" 💾 Database:       {app.config['SQLALCHEMY_DATABASE_URI']}")
    print("=" * 70)
    print("\n📋 Quick Start:")
    print("   1. Initialize database: python database/db_init.py")
    print("   2. Login with: admin / admin123")
    print("   3. Change password after first login!")
    print("=" * 70)
    print("\n⚡ Server starting...\n")
    
    # Run server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )

