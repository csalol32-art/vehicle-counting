import cv2
import numpy as np
import supervision as sv


def draw_results(frame, detections, tracks, total_count, line_position, frame_height):
    """Отрисовка результатов на кадре"""
    annotated = frame.copy()
    
    # Линия подсчёта
    line_y = int(line_position * frame_height)
    cv2.line(annotated, (0, line_y), (frame.shape[1], line_y), (0, 255, 0), 2)
    
    # Отрисовка треков
    for track in tracks:
        x1, y1, x2, y2, track_id = track[:5]
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(annotated, f"ID: {int(track_id)}", 
                   (int(x1), int(y1) - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Счётчик
    cv2.putText(annotated, f"Total: {total_count}", 
               (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    return annotated

