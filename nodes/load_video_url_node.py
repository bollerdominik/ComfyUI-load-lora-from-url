import math
import os
import time
import requests
from io import BytesIO
import folder_paths
import cv2
import torch
import av
from comfy.comfy_types import ComfyNodeABC


def load_video(video_source):
    if video_source.startswith('http'):
        print(f"Downloading video from: {video_source}")
        response = requests.get(video_source, timeout=(10, 120))  # (connect, read) in seconds
        response.raise_for_status()

        # Get filename from URL, removing query parameters
        url_path = video_source.split('?')[0]  # Remove query parameters
        file_name = url_path.split('/')[-1]

        # If no valid filename found, create one
        if not file_name or '.' not in file_name:
            file_name = "downloaded_video.mp4"

        # Clean filename of invalid characters for Windows
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            file_name = file_name.replace(char, '_')

        # Save to temp file
        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, file_name)

        with open(temp_path, 'wb') as f:
            f.write(response.content)

        return temp_path, file_name
    else:
        # Local file path
        if os.path.exists(video_source):
            file_name = os.path.basename(video_source)
            return video_source, file_name
        else:
            raise FileNotFoundError(f"Video file not found: {video_source}")


class LoadVideoByUrlOrPath(ComfyNodeABC):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "url_or_path": ("STRING", {"multiline": True, "dynamicPrompts": False})
            },
            "optional": {
                "duration": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1e5,
                    "step": 0.001,
                    "tooltip": "Trim the video to this many seconds, starting at 0s. 0 means no trimming.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("frames", "fps", "audio", "video_info")
    FUNCTION = "load"
    CATEGORY = "image/video"

    def extract_frames(self, video_path, duration=0.0):
        """Extract frames from video and return as torch tensor along with fps and metadata.

        If duration > 0, only frames whose timestamp is before `duration` seconds are
        kept (same cutoff as the built-in Trim Video node, which always starts at 0s)."""
        from comfy.model_management import throw_exception_if_processing_interrupted

        video_cap = cv2.VideoCapture(video_path)
        if not video_cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        # Get video properties
        fps = video_cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Match the built-in trim: keep frames with timestamp < duration.
        max_frames = None
        if duration and fps and fps > 0:
            max_frames = int(math.ceil(duration * fps - 1e-9))

        # Frames are written straight into one tensor. Collecting them in a list and
        # stacking needs twice the RAM, and on hosts with fragmented memory numpy's
        # huge page requests for such big arrays can take many minutes.
        if total_frames > 0:
            capacity = min(total_frames, max_frames) if max_frames is not None else total_frames
        else:
            capacity = 64
        frames_tensor = None
        frame = None
        rgb = None
        frame_count = 0
        start = time.monotonic()

        try:
            while max_frames is None or frame_count < max_frames:
                throw_exception_if_processing_interrupted()

                # Passing the previous arrays reuses their memory
                ret, frame = video_cap.read(frame)
                if not ret:
                    break
                # Convert BGR to RGB (opencv loads as BGR)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=rgb)

                if frames_tensor is None:
                    frames_tensor = torch.empty((max(1, capacity), *rgb.shape), dtype=torch.float32)
                elif frame_count == frames_tensor.shape[0]:
                    # The file has more frames than its header says
                    frames_tensor = torch.cat((frames_tensor, torch.empty_like(frames_tensor)))

                # Convert to float32 and normalize to [0,1] range
                frames_tensor[frame_count].copy_(torch.from_numpy(rgb)).div_(255.0)
                frame_count += 1
        finally:
            video_cap.release()

        if frame_count == 0:
            raise ValueError(f"No frames extracted from video: {video_path}")

        # Shape [num_frames, height, width, channels]
        frames_tensor = frames_tensor[:frame_count]
        print(f"Loaded {frame_count} video frames in {time.monotonic() - start:.1f}s")

        meta = {
            "fps": float(fps),
            "total_frames": total_frames,
            "width": width,
            "height": height,
        }

        return frames_tensor, float(fps), meta

    def extract_audio(self, video_path, duration=0.0):
        """Extract audio from video and return as ComfyUI AUDIO dict, or None if no audio.

        If duration > 0, the audio is trimmed to the first `duration` seconds."""
        try:
            with av.open(video_path) as container:
                if not container.streams.audio:
                    return None

                stream = container.streams.audio[0]
                sample_rate = stream.codec_context.sample_rate
                n_channels = stream.channels

                audio_frames = []
                for frame in container.decode(streams=stream.index):
                    if duration and frame.time is not None and frame.time > duration:
                        break
                    buf = torch.from_numpy(frame.to_ndarray())
                    if buf.shape[0] != n_channels:
                        buf = buf.view(-1, n_channels).t()
                    audio_frames.append(buf)

                if not audio_frames:
                    return None

                waveform = torch.cat(audio_frames, dim=1)
                if duration:
                    waveform = waveform[..., :int(duration * sample_rate)]
                    if waveform.shape[-1] == 0:
                        return None

                # Convert to float32 PCM
                if not waveform.dtype.is_floating_point:
                    if waveform.dtype == torch.int16:
                        waveform = waveform.float() / (2 ** 15)
                    elif waveform.dtype == torch.int32:
                        waveform = waveform.float() / (2 ** 31)

                return {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}
        except Exception:
            return None

    def load(self, url_or_path, duration=0.0):
        print(f"Loading video from: {url_or_path}")
        duration = max(0.0, float(duration or 0.0))
        if duration:
            print(f"Trimming video to the first {duration}s")
        video_path, name = load_video(url_or_path)
        frames, fps, meta = self.extract_frames(video_path, duration)
        audio = self.extract_audio(video_path, duration)

        # Build VHS_VIDEOINFO dict in the same format as comfyui-videohelpersuite.
        # This node loads every frame at native resolution, so loaded_* mirrors source_*
        # (loaded_frame_count is the count actually decoded).
        loaded_frame_count = int(frames.shape[0])
        source_duration = meta["total_frames"] / meta["fps"] if meta["fps"] else 0
        loaded_duration = loaded_frame_count / fps if fps else 0
        video_info = {
            "source_fps": meta["fps"],
            "source_frame_count": meta["total_frames"],
            "source_duration": source_duration,
            "source_width": meta["width"],
            "source_height": meta["height"],
            "loaded_fps": fps,
            "loaded_frame_count": loaded_frame_count,
            "loaded_duration": loaded_duration,
            "loaded_width": meta["width"],
            "loaded_height": meta["height"],
        }
        return (frames, fps, audio, video_info)


if __name__ == "__main__":
    # Test with a sample video URL (commented out for safety)
    # video_path, name = load_video("https://example.com/sample.mp4")
    # print(f"Loaded video: {name} from {video_path}")
    pass