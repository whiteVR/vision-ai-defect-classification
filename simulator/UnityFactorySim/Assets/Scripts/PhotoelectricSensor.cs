using UnityEngine;

public sealed class PhotoelectricSensor : MonoBehaviour
{
    public PLCController plcController;

    void OnTriggerEnter(Collider other)
    {
        var product = other.GetComponent<ProductUnit>();
        if (product == null || product.IsInspected)
        {
            return;
        }

        if (plcController == null)
        {
            Debug.LogWarning("PhotoelectricSensor.plcController is not assigned.");
            return;
        }

        plcController.OnProductDetected(product);
    }
}

