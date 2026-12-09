from flask import Blueprint, render_template

cara_penggunaan_bp = Blueprint(
    'cara_penggunaan',
    __name__
)

@cara_penggunaan_bp.route('/cara-penggunaan')
def cara_penggunaan():
    return render_template('cara_penggunaan.html')
