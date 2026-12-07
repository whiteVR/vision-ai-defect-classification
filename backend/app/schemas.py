from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    device: str


class PredictRequest(BaseModel):
    image_id: str = Field(default="unity_product")
    defect_type_hint: str | None = Field(default=None)
    session_id: str | None = Field(default=None)

    # Unity가 알고 있는 실제 정답 라벨이다.
    # 시뮬레이션 환경에서만 존재하며, 실제 산업 라인에서는 비어 있다.
    # 대시보드가 정확도/정밀도/재현율을 계산하려면 이 값이 필요하다.
    ground_truth: str | None = Field(default=None)


class SpawnRequest(BaseModel):
    image_id: str = Field(default="unity_product")
    session_id: str | None = Field(default=None)


class PredictResponse(BaseModel):
    image_id: str
    prediction: str
    defect_type: str
    confidence: float
    anomaly_score: float
    threshold: float
    inference_ms: float
    heatmap_url: str | None
    timestamp: str

    # 요청에 담겨 온 정답 라벨을 그대로 돌려준다.
    # good | bent | color | flip | scratch | None
    ground_truth: str | None = None
    session_id: str | None = None
    status: str = "completed"


class StatisticsResponse(BaseModel):
    session_id: str | None = None
    spawned_count: int = 0
    total_count: int
    inspection_completed_count: int = 0
    inspection_failed_count: int = 0
    in_flight_count: int = 0
    good_count: int
    defect_count: int
    defect_rate: float
    average_inference_ms: float
    throughput_ppm: float

    # 정답 라벨이 있는 건에 한해 계산한 지표다.
    labeled_count: int = 0
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
