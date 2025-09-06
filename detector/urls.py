from django.urls import path
from .views import currency_predict_view

urlpatterns = [
    path('detect/', currency_predict_view, name='currency_detect'),
]