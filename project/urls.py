from django.urls import path
from .views import (
    home,
    wild_page,
    detection,
    video_upload,
    video_detect,
    video_feed,
    image_detect,
)

urlpatterns = [
    path('', home, name='home'),
    path('wild', wild_page, name='wild'),
    path('detection', detection, name='detection'),
    path('video-upload', video_upload, name='video_upload'),
    path('video-detect/<str:video_name>', video_detect, name='video_detect'),
    path('video-feed/<str:video_name>', video_feed, name='video_feed'),
    path('image-detect', image_detect, name='image_detect'),
]
