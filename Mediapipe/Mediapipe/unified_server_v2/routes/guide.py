#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sign language guide routes
"""
from flask import Blueprint, render_template
from utils.decorators import login_required, active_required
import os
from config import Config

guide_bp = Blueprint('guide', __name__, url_prefix='/guide')


# Vietnamese Sign Language alphabet
VSL_ALPHABET = [
    {'letter': 'A', 'image': 'a.jpg', 'description': 'Chữ A trong ngôn ngữ ký hiệu'},
    {'letter': 'B', 'image': 'b.jpg', 'description': 'Chữ B trong ngôn ngữ ký hiệu'},
    {'letter': 'C', 'image': 'c.jpg', 'description': 'Chữ C trong ngôn ngữ ký hiệu'},
    {'letter': 'D', 'image': 'd.jpg', 'description': 'Chữ D trong ngôn ngữ ký hiệu'},
    {'letter': 'Đ', 'image': 'đ.jpg', 'description': 'Chữ Đ trong ngôn ngữ ký hiệu'},
    {'letter': 'E', 'image': 'e.jpg', 'description': 'Chữ E trong ngôn ngữ ký hiệu'},
    {'letter': 'G', 'image': 'g.jpg', 'description': 'Chữ G trong ngôn ngữ ký hiệu'},
    {'letter': 'H', 'image': 'h.jpg', 'description': 'Chữ H trong ngôn ngữ ký hiệu'},
    {'letter': 'I', 'image': 'i.jpg', 'description': 'Chữ I trong ngôn ngữ ký hiệu'},
    {'letter': 'K', 'image': 'k.jpg', 'description': 'Chữ K trong ngôn ngữ ký hiệu'},
    {'letter': 'L', 'image': 'l.jpg', 'description': 'Chữ L trong ngôn ngữ ký hiệu'},
    {'letter': 'M', 'image': 'm.jpg', 'description': 'Chữ M trong ngôn ngữ ký hiệu'},
    {'letter': 'N', 'image': 'n.jpg', 'description': 'Chữ N trong ngôn ngữ ký hiệu'},
    {'letter': 'O', 'image': 'o.jpg', 'description': 'Chữ O trong ngôn ngữ ký hiệu'},
    {'letter': 'P', 'image': 'p.jpg', 'description': 'Chữ P trong ngôn ngữ ký hiệu'},
    {'letter': 'Q', 'image': 'q.jpg', 'description': 'Chữ Q trong ngôn ngữ ký hiệu'},
    {'letter': 'R', 'image': 'r.jpg', 'description': 'Chữ R trong ngôn ngữ ký hiệu'},
    {'letter': 'S', 'image': 's.jpg', 'description': 'Chữ S trong ngôn ngữ ký hiệu'},
    {'letter': 'T', 'image': 't.jpg', 'description': 'Chữ T trong ngôn ngữ ký hiệu'},
    {'letter': 'U', 'image': 'u.jpg', 'description': 'Chữ U trong ngôn ngữ ký hiệu'},
    {'letter': 'V', 'image': 'v.jpg', 'description': 'Chữ V trong ngôn ngữ ký hiệu'},
    {'letter': 'X', 'image': 'x.jpg', 'description': 'Chữ X trong ngôn ngữ ký hiệu'},
    {'letter': 'Y', 'image': 'y.jpg', 'description': 'Chữ Y trong ngôn ngữ ký hiệu'},
    {'letter': "'", 'image': "'.jpg", 'description': 'Dấu phẩy trên trong ngôn ngữ ký hiệu'},
    {'letter': '^', 'image': '^.jpg', 'description': 'Dấu mũ trong ngôn ngữ ký hiệu'},
]


@guide_bp.route('/')
@login_required
@active_required
def index():
    """Guide homepage"""
    return render_template('guide/index.html')


@guide_bp.route('/alphabet')
@login_required
@active_required
def alphabet():
    """Vietnamese sign language alphabet"""
    return render_template('guide/alphabet.html', alphabet=VSL_ALPHABET)


@guide_bp.route('/getting-started')
@login_required
@active_required
def getting_started():
    """Getting started guide"""
    return render_template('guide/getting_started.html')


@guide_bp.route('/raspberry-pi-setup')
@login_required
@active_required
def raspberry_pi_setup():
    """Raspberry Pi setup guide"""
    return render_template('guide/raspberry_pi_setup.html')


@guide_bp.route('/troubleshooting')
@login_required
@active_required
def troubleshooting():
    """Troubleshooting guide"""
    return render_template('guide/troubleshooting.html')

