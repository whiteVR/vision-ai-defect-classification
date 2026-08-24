using UnityEngine;

public sealed class ConveyorTextureScroller : MonoBehaviour
{
    public Renderer beltRenderer;
    public Collider beltCollider;
    public float beltSpeedMetersPerSecond = 0.2f;
    public Vector3 localMoveDirection = Vector3.right;
    public bool moveRigidbodiesOnContact = true;
    public bool keepProductsOnCenter = true;
    public float centerCorrectionSpeed = 1.5f;
    public Vector2 textureScrollDirection = new Vector2(1f, 0f);
    public float textureMetersPerTile = 1f;
    public string textureProperty = "_BaseMap";
    public bool tryMainTexFallback = true;
    public bool logResolvedProperty = true;

    Material runtimeMaterial;
    string activeTextureProperty;

    void Awake()
    {
        if (beltRenderer == null)
        {
            beltRenderer = GetComponent<Renderer>();
        }

        if (beltCollider == null)
        {
            beltCollider = GetComponent<Collider>();
        }

        if (beltRenderer != null)
        {
            runtimeMaterial = beltRenderer.material;
            activeTextureProperty = ResolveTextureProperty(runtimeMaterial);
            if (logResolvedProperty && !string.IsNullOrEmpty(activeTextureProperty))
            {
                Debug.Log($"ConveyorTextureScroller uses {activeTextureProperty} on {runtimeMaterial.name}.");
            }
        }
        else
        {
            Debug.LogWarning("ConveyorTextureScroller needs a belt Renderer.");
        }
    }

    void Update()
    {
        if (runtimeMaterial == null || string.IsNullOrEmpty(activeTextureProperty))
        {
            return;
        }

        var offset = runtimeMaterial.GetTextureOffset(activeTextureProperty);
        offset += TextureOffsetDelta() * Time.deltaTime;
        runtimeMaterial.SetTextureOffset(activeTextureProperty, offset);
    }

    void OnCollisionStay(Collision collision)
    {
        if (!moveRigidbodiesOnContact || collision.rigidbody == null)
        {
            return;
        }

        MoveRigidbodyOnBelt(collision.rigidbody);
    }

    void OnTriggerStay(Collider other)
    {
        if (!moveRigidbodiesOnContact || other.attachedRigidbody == null)
        {
            return;
        }

        MoveRigidbodyOnBelt(other.attachedRigidbody);
    }

    void MoveRigidbodyOnBelt(Rigidbody body)
    {
        var moveDirection = WorldMoveDirection();
        var beltVelocity = moveDirection * beltSpeedMetersPerSecond;
        var currentVelocity = body.linearVelocity;

        if (keepProductsOnCenter && beltCollider != null)
        {
            var lateralCorrection = CenterCorrectionVelocity(body.position, moveDirection);
            beltVelocity += lateralCorrection;
        }

        body.linearVelocity = new Vector3(
            beltVelocity.x,
            currentVelocity.y,
            beltVelocity.z
        );
    }

    Vector3 CenterCorrectionVelocity(Vector3 productPosition, Vector3 moveDirection)
    {
        var beltCenter = beltCollider.bounds.center;
        var lateralDirection = Vector3.Cross(Vector3.up, moveDirection).normalized;
        var lateralOffset = Vector3.Dot(productPosition - beltCenter, lateralDirection);
        return -lateralDirection * lateralOffset * centerCorrectionSpeed;
    }

    Vector3 WorldMoveDirection()
    {
        var direction = localMoveDirection.sqrMagnitude > 0f
            ? localMoveDirection.normalized
            : Vector3.right;

        direction = transform.TransformDirection(direction);
        direction.y = 0f;
        return direction.sqrMagnitude > 0f ? direction.normalized : Vector3.right;
    }

    Vector2 TextureOffsetDelta()
    {
        var direction = textureScrollDirection.sqrMagnitude > 0f
            ? textureScrollDirection.normalized
            : Vector2.right;

        var metersPerTile = Mathf.Max(textureMetersPerTile, 0.001f);
        return direction * (beltSpeedMetersPerSecond / metersPerTile);
    }

    string ResolveTextureProperty(Material material)
    {
        if (material.HasProperty(textureProperty))
        {
            return textureProperty;
        }

        var candidates = new[]
        {
            "_BaseMap",
            "_MainTex",
            "_BaseColorMap",
            "_BaseColorTexture",
            "baseColorTexture",
            "BaseColorTexture"
        };

        foreach (var candidate in candidates)
        {
            if (material.HasProperty(candidate))
            {
                return candidate;
            }
        }

        if (tryMainTexFallback && material.HasProperty("_MainTex"))
        {
            return "_MainTex";
        }

        Debug.LogWarning($"Material {material.name} has no {textureProperty} or _MainTex texture property.");
        return string.Empty;
    }
}
