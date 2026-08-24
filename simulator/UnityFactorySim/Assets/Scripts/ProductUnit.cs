using UnityEngine;

public sealed class ProductUnit : MonoBehaviour
{
    public string imageId = "unity_product";
    public string defectTypeHint = "good";
    public float speedMetersPerSecond = 0.2f;
    public bool IsInspected { get; private set; }
    public PredictionResult LastResult { get; private set; }

    void Update()
    {
        transform.position += Vector3.forward * speedMetersPerSecond * Time.deltaTime;
    }

    public void ApplyInspectionResult(PredictionResult result)
    {
        LastResult = result;
        IsInspected = true;

        var renderer = GetComponent<Renderer>();
        if (renderer == null)
        {
            return;
        }

        renderer.material.color = result.prediction == "defect" ? Color.red : Color.green;
    }
}

