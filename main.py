import cv2
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv
from tqdm import tqdm

from boxmot.trackers import ByteTrack, BotSort, DeepOcSort, OcSort, StrongSort

from utils.visualization import draw_results
from utils.logger import save_results


class VehicleCounter:
    def __init__(self, detector_model, tracker_type, video_path, line_position=0.5):
        self.detector = YOLO(detector_model) if isinstance(detector_model, str) else detector_model
        self.tracker_type = tracker_type
        self.video_path = video_path
        self.line_position = line_position
        self.tracker = self._init_tracker(tracker_type)
        self.total_vehicles = 0
        self.crossed_ids = set()
        self.track_history = {}
        self.frame_times = []
        self.detections_per_frame = []
        self.frame_height = None

    def _init_tracker(self, tracker_type):
        if tracker_type == 'bytetrack':
            return ByteTrack(track_thresh=0.5, track_buffer=30, match_thresh=0.8, frame_rate=30)
        elif tracker_type == 'botsort':
            return BotSort(track_high_thresh=0.5, track_low_thresh=0.1, new_track_thresh=0.6,
                           track_buffer=30, match_thresh=0.8)
        elif tracker_type == 'deepocsort':
            return DeepOcSort(max_dist=0.2, min_confidence=0.3, nms_max_overlap=0.5,
                              max_iou_distance=0.7, max_age=70, n_init=3)
        elif tracker_type == 'ocsort':
            return OcSort(det_thresh=0.3, max_age=30, min_hits=3, iou_threshold=0.3)
        elif tracker_type == 'strongsort':
            return StrongSort(max_dist=0.2, min_confidence=0.3, nms_max_overlap=0.5,
                              max_iou_distance=0.7, max_age=70, n_init=3)
        else:
            raise ValueError(f"Unknown tracker type: {tracker_type}")

    def _count_crossings(self, track_id, current_position, previous_position):
        prev_y = previous_position[1]
        curr_y = current_position[1]
        line_y = int(self.line_position * self.frame_height)
        if (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y):
            if track_id not in self.crossed_ids:
                self.crossed_ids.add(track_id)
                self.total_vehicles += 1
                return True
        return False

    def process_video(self, output_path=None, save_video=True):
        cap = cv2.VideoCapture(self.video_path)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if save_video and output_path:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(str(output_path).replace('.mp4', '.avi'), fourcc, fps,
                                  (frame_width, self.frame_height))

        with tqdm(total=total_frames, desc=f"Processing {self.tracker_type}") as pbar:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                start_time = time.time()
                results = self.detector(frame, imgsz=640, conf=0.3, iou=0.5)
                detections = sv.Detections.from_ultralytics(results[0])

                vehicle_classes = [2, 3, 5, 7]
                if len(detections) > 0:
                    mask = np.isin(detections.class_id, vehicle_classes)
                    detections = detections[mask]

                tracks = []
                if len(detections) > 0:
                    # Формируем массив dets в формате [x1, y1, x2, y2, confidence, class_id]
                    dets = np.concatenate([
                        detections.xyxy,
                        detections.confidence.reshape(-1, 1),
                        detections.class_id.reshape(-1, 1)
                    ], axis=1)
                    # Обновляем трекер
                    tracks = self.tracker.update(dets, frame)

                for track in tracks:
                    track_id = int(track[4])
                    bbox = track[:4]
                    center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)

                    if track_id not in self.track_history:
                        self.track_history[track_id] = []

                    if self.track_history[track_id]:
                        prev_center = self.track_history[track_id][-1]
                        self._count_crossings(track_id, center, prev_center)

                    self.track_history[track_id].append(center)

                self.frame_times.append(time.time() - start_time)
                self.detections_per_frame.append(len(detections))

                if save_video:
                    annotated_frame = draw_results(
                        frame, detections, tracks,
                        self.total_vehicles, self.line_position, self.frame_height
                    )
                    out.write(annotated_frame)

                pbar.update(1)

        cap.release()
        if save_video and output_path:
            out.release()

        return self._compute_metrics(total_frames, fps)

    def _compute_metrics(self, total_frames, fps):
        avg_fps = 1 / np.mean(self.frame_times) if self.frame_times else 0
        return {
            'tracker_type': self.tracker_type,
            'total_vehicles': self.total_vehicles,
            'total_frames': total_frames,
            'avg_fps': avg_fps,
            'avg_inference_time_ms': np.mean(self.frame_times) * 1000 if self.frame_times else 0,
            'std_inference_time_ms': np.std(self.frame_times) * 1000 if self.frame_times else 0,
            'avg_detections_per_frame': np.mean(self.detections_per_frame) if self.detections_per_frame else 0,
            'unique_tracks': len(self.track_history)
        }


def run_experiment(detector_path, video_path, trackers, output_dir):
    results = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for tracker_name in trackers:
        print(f"\n=== Running {tracker_name} ===")
        try:
            counter = VehicleCounter(detector_path, tracker_name, video_path)
            output_path = output_dir / f"output_{tracker_name}.avi"
            metrics = counter.process_video(str(output_path))
            results.append(metrics)
            print(f"  ✅ Total vehicles: {metrics['total_vehicles']}")
            print(f"  ✅ Average FPS: {metrics['avg_fps']:.2f}")
            print(f"  ✅ Avg inference time: {metrics['avg_inference_time_ms']:.2f} ms")
            print(f"  ✅ Unique tracks: {metrics['unique_tracks']}")
        except Exception as e:
            print(f"  ❌ ERROR with {tracker_name}: {e}")
            # Продолжаем со следующим трекером

    if results:
        df = pd.DataFrame(results)
        df.to_excel(output_dir / 'comparison_results.xlsx', index=False)
        save_results(df.to_dict('records'), output_dir / 'results.json')
        print(f"\n✅ Results saved for {len(results)} trackers")
    else:
        print("\n❌ No results to save")

    return pd.DataFrame(results) if results else pd.DataFrame()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--detector', type=str, default='models/yolov8n.pt', help='YOLO model path')
    parser.add_argument('--trackers', nargs='+',
                       default=['bytetrack', 'botsort', 'deepocsort', 'ocsort', 'strongsort'],
                       help='List of trackers: bytetrack, botsort, deepocsort, ocsort, strongsort')
    parser.add_argument('--output', type=str, default='./results', help='Output directory')
    args = parser.parse_args()

    df_results = run_experiment(args.detector, args.video, args.trackers, args.output)

    if not df_results.empty:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        df_results.to_excel(output_dir / 'comparison_results.xlsx', index=False)
        save_results(df_results.to_dict('records'), output_dir / 'results.json')
        print("\n=== Final Results ===")
        print(df_results.to_string())
    else:
        print("No results to display.")