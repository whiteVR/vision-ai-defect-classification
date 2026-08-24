using System;
using System.Collections;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

[Serializable]
public sealed class PredictionRequest
{
    public string image_id;
    public string defect_type_hint;
}

[Serializable]
public sealed class PredictionResult
{
    public string image_id;
    public string prediction;
    public string defect_type;
    public float confidence;
    public float anomaly_score;
    public float threshold;
    public float inference_ms;
    public string heatmap_url;
    public string timestamp;
}

public sealed class InferenceClient : MonoBehaviour
{
    public string apiBaseUrl = "http://127.0.0.1:8000";

    public IEnumerator Predict(ProductUnit product, Action<PredictionResult> onComplete)
    {
        var requestBody = new PredictionRequest
        {
            image_id = product.imageId,
            defect_type_hint = product.defectTypeHint
        };

        var json = JsonUtility.ToJson(requestBody);
        var body = Encoding.UTF8.GetBytes(json);
        using var request = new UnityWebRequest($"{apiBaseUrl}/api/predict", "POST");
        request.uploadHandler = new UploadHandlerRaw(body);
        request.downloadHandler = new DownloadHandlerBuffer();
        request.SetRequestHeader("Content-Type", "application/json");

        yield return request.SendWebRequest();

        if (request.result != UnityWebRequest.Result.Success)
        {
            Debug.LogWarning($"Predict request failed: {request.error}");
            onComplete?.Invoke(null);
            yield break;
        }

        var result = JsonUtility.FromJson<PredictionResult>(request.downloadHandler.text);
        Debug.Log($"AI result: {result.image_id} {result.prediction} {result.defect_type} score={result.anomaly_score}");
        onComplete?.Invoke(result);
    }
}

