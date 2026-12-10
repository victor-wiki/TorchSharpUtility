using NumSharp;
using System.Collections;
using TorchSharp;
using static TorchSharp.torch;

namespace TorchSharpUtility.Helper
{
    public class TorchHelper
    {
        public static Array GetArray(torch.Tensor tensor)
        {
            var list = tensor.tolist();
            var arrayList = tensor.tolist() as ArrayList;

            if (arrayList.Count > 0)
            {
                var dtype = tensor.dtype;

                if (dtype == torch.ScalarType.Float32 || dtype == torch.ScalarType.Float16)
                {
                    return GetFloatArray(list);
                }
                else if (dtype == torch.ScalarType.Int32)
                {
                    return GetInt32Array(list);
                }
                else if (dtype == torch.ScalarType.Int64)
                {
                    return GetInt64Array(list);
                }
                else
                {
                    throw new NotImplementedException();
                }
            }

            return Array.Empty<int>();
        }

        public static Array GetArray(NDArray array)
        {
            var type = array.dtype;

            if (type == typeof(int))
            {
                return array.ToArray<Int32>();
            }
            else if (type == typeof(long))
            {
                return array.ToArray<Int64>();
            }
            else if (type == typeof(float))
            {
                return array.ToArray<float>();
            }
            else if (type == typeof(bool))
            {
                return array.ToArray<bool>();
            }

            throw new NotFiniteNumberException();
        }

        public static Int32[] GetInt32Array(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (int)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToInt32()).ToArray();
        }

        public static Int64[] GetInt64Array(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (long)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToInt64()).ToArray();
        }

        public static float[] GetFloatArray(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (float)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToSingle()).ToArray();
        }

        public static double[] GetDoubleArray(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (double)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToDouble()).ToArray();
        }

        public static bool[] GetBooleanArray(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (bool)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToBoolean()).ToArray();
        }

        public static byte[] GetByteArray(object obj)
        {
            if (obj is List<object> list)
            {
                return list.Select(item => (byte)item).ToArray();
            }

            return GetScalars(obj).Select(item => item.ToByte()).ToArray();
        }

        private static Scalar[] GetScalars(object obj)
        {
            return (obj as ArrayList).ToArray().Select(item => item as Scalar).ToArray();
        }

        public static T[,] Get2DimensonArray<T>(NDArray array) where T : unmanaged
        {
            var shape = array.shape;

            T[,] result = new T[shape[0], shape[1]];

            for (int i = 0; i < result.GetLength(0); i++)
            {
                for (int j = 0; j < result.GetLength(1); j++)
                {
                    result[i, j] = array[i][j].item<T>();
                }
            }

            return result;
        }

        public static T[,,] Get3DimensonArray<T>(NDArray array) where T : unmanaged
        {
            var shape = array.shape;

            T[,,] result = new T[shape[0], shape[1], shape[2]];

            for (int i = 0; i < result.GetLength(0); i++)
            {
                for (int j = 0; j < result.GetLength(1); j++)
                {
                    for (int k = 0; k < result.GetLength(2); k++)
                    {
                        result[i, j, k] = array[i][j][k].item<T>();
                    }
                }
            }

            return result;
        }

        public static T[,] Get2DimensonArray<T>(torch.Tensor tensor)
        {
            var shape = tensor.shape;
            var (d1, d2) = (shape[0], shape[1]);

            T[,] result = new T[d1, d2];

            var obj = tensor.tolist();
            ArrayList arrayList = obj as ArrayList;

            int i = 0;

            foreach (var item in arrayList)
            {
                var subArrayList = item as ArrayList;

                int j = 0;

                foreach (Scalar subItem in subArrayList)
                {
                    dynamic value = GetScalarValue<T>(subItem);

                    result[i, j] = (T)value;

                    j++;
                }

                i++;
            }

            return result;
        }

        public static T[,,] Get3DimensonArray<T>(torch.Tensor tensor)
        {
            var shape = tensor.shape;
            var (d1, d2, d3) = (shape[0], shape[1], shape[2]);

            var obj = tensor.tolist();

            T[,,] result = new T[d1, d2, d3];

            ArrayList arrayList = obj as ArrayList;

            int i = 0;

            foreach (var item in arrayList)
            {
                var subArrayList = item as ArrayList;

                int j = 0;

                foreach (var subItem in subArrayList)
                {
                    var subSubArrayList = subItem as ArrayList;

                    int k = 0;

                    foreach (Scalar subSubItem in subSubArrayList)
                    {
                        dynamic value = GetScalarValue<T>(subSubItem);

                        result[i, j, k] = (T)value;

                        k++;
                    }

                    j++;
                }

                i++;
            }

            return result;
        }

        private static dynamic GetScalarValue<T>(Scalar scalar)
        {
            dynamic value = null;
            Type dtype = typeof(T);

            if (dtype == typeof(float))
            {
                value = scalar.ToSingle();
            }
            else if (dtype == typeof(double))
            {
                value = scalar.ToDouble();
            }
            else if (dtype == typeof(Int32))
            {
                value = scalar.ToInt32();
            }
            else if (dtype == typeof(Int64))
            {
                value = scalar.ToInt64();
            }
            else if (dtype == typeof(bool))
            {
                value = scalar.ToBoolean();
            }
            else if (dtype == typeof(byte))
            {
                value = scalar.ToByte();
            }
            else
            {
                value = scalar.ToString();
            }

            return value;
        }

        public static ScalarType NDArrayTypeToScalarType(Type type)
        {
            if (type == typeof(bool))
            {
                return ScalarType.Bool;
            }
            else if (type == typeof(byte))
            {
                return ScalarType.Byte;
            }
            else if (type == typeof(short))
            {
                return ScalarType.Int16;
            }
            else if (type == typeof(int))
            {
                return ScalarType.Int32;
            }
            else if (type == typeof(long))
            {
                return ScalarType.Int64;
            }
            else if (type == typeof(float))
            {
                return ScalarType.Float32;
            }
            else if (type == typeof(double))
            {
                return ScalarType.Float64;
            }
            else if (type == typeof(decimal))
            {
                return ScalarType.Float64;
            }

            throw new NotImplementedException($"\"{type.Name}\" has no ScalarType.");
        }

        public static torch.Tensor NDArrayToTensor<T>(NDArray array)
        {
            var shape = array.shape;
            var data = array.tolist();
            var dtype = typeof(T);

            if (shape.Length == 1)
            {
                if (dtype == typeof(bool))
                {
                    return torch.tensor(GetBooleanArray(data));
                }
                if (dtype == typeof(byte))
                {
                    return torch.tensor(GetByteArray(data));
                }
                else if (dtype == typeof(int))
                {
                    return torch.tensor(GetInt32Array(data));
                }
                else if (dtype == typeof(long))
                {
                    return torch.tensor(GetInt64Array(data));
                }
                else if (dtype == typeof(float))
                {
                    return torch.tensor(GetFloatArray(data));
                }
                else if (dtype == typeof(double))
                {
                    return torch.tensor(GetDoubleArray(data));
                }
            }
            else if (shape.Length == 2)
            {
                if (dtype == typeof(bool))
                {
                    return torch.tensor(Get2DimensonArray<bool>(array));
                }
                if (dtype == typeof(byte))
                {
                    return torch.tensor(Get2DimensonArray<byte>(array));
                }
                else if (dtype == typeof(int))
                {
                    return torch.tensor(Get2DimensonArray<int>(array));
                }
                else if (dtype == typeof(long))
                {
                    return torch.tensor(Get2DimensonArray<long>(array));
                }
                else if (dtype == typeof(float))
                {
                    return torch.tensor(Get2DimensonArray<float>(array));
                }
                else if (dtype == typeof(double))
                {
                    return torch.tensor(Get2DimensonArray<double>(array));
                }
            }
            else if (shape.Length == 3)
            {
                if (dtype == typeof(bool))
                {
                    return torch.tensor(Get3DimensonArray<bool>(array));
                }
                if (dtype == typeof(byte))
                {
                    return torch.tensor(Get3DimensonArray<byte>(array));
                }
                else if (dtype == typeof(int))
                {
                    return torch.tensor(Get3DimensonArray<int>(array));
                }
                else if (dtype == typeof(long))
                {
                    return torch.tensor(Get3DimensonArray<long>(array));
                }
                else if (dtype == typeof(float))
                {
                    return torch.tensor(Get3DimensonArray<float>(array));
                }
                else if (dtype == typeof(double))
                {
                    return torch.tensor(Get3DimensonArray<double>(array));
                }
            }
            else
            {
                throw new NotImplementedException($"It hasn't implemented for shape with dimensions: {shape.Length}");
            }

            throw new NotImplementedException($"dtype \"{dtype.Name}\" hasn't been implemented.");
        }

        public static NDArray TensorToNDArray<T>(torch.Tensor tensor)
        {
            var data = tensor.tolist();
            var shape = tensor.shape;
            var dtype = typeof(T);

            if (shape.Length == 1)
            {
                List<T> result = new List<T>();

                ArrayList arrayList = data as ArrayList;

                foreach (Scalar item in arrayList)
                {
                    dynamic value = GetScalarValue<T>(item);

                    result.Add(value);
                }

                if (dtype == typeof(bool))
                {
                    return np.array(GetBooleanArray(result));
                }
                if (dtype == typeof(byte))
                {
                    return np.array(GetByteArray(result));
                }
                else if (dtype == typeof(int))
                {
                    return np.array(GetInt32Array(result));
                }
                else if (dtype == typeof(long))
                {
                    return np.array(GetInt64Array(result));
                }
                else if (dtype == typeof(float))
                {
                    return np.array(GetFloatArray(result));
                }
                else if (dtype == typeof(double))
                {
                    return np.array(GetDoubleArray(result));
                }
            }
            else if (shape.Length == 2)
            {
                return np.array(Get2DimensonArray<T>(tensor));
            }
            else if (shape.Length == 3)
            {
                return np.array(Get3DimensonArray<T>(tensor));
            }
            else
            {
                throw new NotImplementedException($"It hasn't implemented for shape with dimensions: {shape.Length}");
            }

            throw new NotImplementedException($"dtype \"{dtype.Name}\" hasn't been implemented.");
        }
    }
}
