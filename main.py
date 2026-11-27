from pipeline import run_pipeline


def main():
    result = run_pipeline(
        input_path="input_videos/video_3.mp4",
        output_path="output_videos/output_video.avi",
        use_stubs=False,
    )
    print(result)


if __name__ == "__main__":
    main()