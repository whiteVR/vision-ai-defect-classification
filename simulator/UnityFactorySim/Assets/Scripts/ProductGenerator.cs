using UnityEngine;

public sealed class ProductGenerator : MonoBehaviour
{
    public ProductUnit productPrefab;
    public float spawnIntervalSeconds = 1.5f;
    public float conveyorSpeedMetersPerSecond = 0.2f;

    int sequence;
    float elapsed;
    readonly string[] defectHints = { "good", "good", "good", "bent", "color", "flip", "scratch" };

    void Update()
    {
        elapsed += Time.deltaTime;
        if (elapsed < spawnIntervalSeconds)
        {
            return;
        }

        elapsed = 0f;
        SpawnProduct();
    }

    void SpawnProduct()
    {
        if (productPrefab == null)
        {
            Debug.LogWarning("ProductGenerator.productPrefab is not assigned.");
            return;
        }

        sequence += 1;
        var product = Instantiate(productPrefab, transform.position, transform.rotation);
        var hint = defectHints[sequence % defectHints.Length];
        product.imageId = $"unity_metal_nut_{sequence:D4}_{hint}";
        product.defectTypeHint = hint;
        product.speedMetersPerSecond = conveyorSpeedMetersPerSecond;
    }
}

