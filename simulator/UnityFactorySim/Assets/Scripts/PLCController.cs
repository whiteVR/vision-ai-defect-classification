using System.Collections;
using UnityEngine;

public sealed class PLCController : MonoBehaviour
{
    public InferenceClient inferenceClient;
    public DiverterActuator diverterActuator;
    public float sensorToCameraDelaySeconds = 0.05f;
    public float decisionToActuatorDelaySeconds = 0.02f;

    public void OnProductDetected(ProductUnit product)
    {
        StartCoroutine(InspectAndSort(product));
    }

    IEnumerator InspectAndSort(ProductUnit product)
    {
        yield return new WaitForSeconds(sensorToCameraDelaySeconds);

        if (inferenceClient == null)
        {
            Debug.LogWarning("PLCController.inferenceClient is not assigned.");
            yield break;
        }

        PredictionResult result = null;
        yield return inferenceClient.Predict(product, value => result = value);

        if (result == null)
        {
            Debug.LogWarning($"Inspection failed for {product.imageId}.");
            yield break;
        }

        product.ApplyInspectionResult(result);
        yield return new WaitForSeconds(decisionToActuatorDelaySeconds);

        if (result.prediction == "defect" && diverterActuator != null)
        {
            diverterActuator.Divert(product);
        }
    }
}

